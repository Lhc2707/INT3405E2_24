#!/usr/bin/env python3
"""Parallel Modular Ablation & Verification Harness for BreakthroughV7Policy (`eval_v7.py`)."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

KEY_4_SCENARIOS = [
    "building_train_2/denver_8",
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
    "building_train_1/fairbanks_1",
]

EXTENDED_8_SCENARIOS = [
    "building_train_1/atlanta_2",
    "building_train_2/denver_8",
    "building_train_8/fairbanks_8",
    "building_train_4/phoenix_8",
    "building_train_8/phoenix_4",
    "building_train_1/fairbanks_1",
    "building_train_5/singapore_4",
    "building_train_7/atlanta_8",
]

STEP0_SCENARIOS = [
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
]

DEFAULT_SPECS: dict[str, dict[str, Any]] = {
    "V4_CORE": {"cls": "v4", "kwargs": {"enable_gen_fix": True, "enable_pump_boiler_u": True, "enable_precool": True, "enable_occ_gating": False}},
    "V7_ZERO": {"cls": "v7", "kwargs": {"enable_graph_obs": False, "enable_bayes_occ": False, "enable_per_ahu_jit": False, "enable_empty_ahu_gate": False}},
    "V7_BAYES": {"cls": "v7", "kwargs": {"enable_graph_obs": False, "enable_bayes_occ": True, "enable_per_ahu_jit": False, "enable_empty_ahu_gate": False}},
    "V7_GRAPH_BAYES": {"cls": "v7", "kwargs": {"enable_graph_obs": True, "enable_bayes_occ": True, "enable_per_ahu_jit": False, "enable_empty_ahu_gate": False}},
    "V7_JIT": {"cls": "v7", "kwargs": {"enable_graph_obs": False, "enable_bayes_occ": False, "enable_per_ahu_jit": True, "enable_empty_ahu_gate": False}},
    "V7_ALL": {"cls": "v7", "kwargs": {"enable_graph_obs": True, "enable_bayes_occ": True, "enable_per_ahu_jit": True, "enable_empty_ahu_gate": True}},
}


def _run_one_job(job: tuple[str, str, dict[str, Any], int, float]) -> dict[str, Any]:
    scenario, tag, spec_def, steps, occ_norm = job
    os.chdir(PROJECT_ROOT)
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from my_policy_v4 import BreakthroughV4Policy
    from my_policy_v7 import BreakthroughV7Policy

    sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / scenario
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = float(occ_norm)
    meta = create_building_meta_data(env, sc_dir)
    act_spec = env.action_spec()

    if spec_def["cls"] == "v4":
        pol = BreakthroughV4Policy(meta, act_spec, **spec_def["kwargs"])
    else:
        pol = BreakthroughV7Policy(meta, act_spec, **spec_def["kwargs"])

    t0 = time.perf_counter()
    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res

    tot_rew = 0.0
    loss_prod = 0.0
    loss_elec = 0.0
    loss_gas = 0.0
    loss_carb = 0.0
    ahu_off = 0
    ahu_tot = 0
    wk_off = 0
    wk_tot = 0
    invalid_actions = 0

    for _ in range(steps):
        action = pol.get_action(obs)
        # Validate action bounds
        c_act = action["continuous_action"]
        d_act = action["discrete_action"]
        if (
            not np.all(np.isfinite(c_act))
            or float(np.min(c_act)) < -1.0001
            or float(np.max(c_act)) > 1.0001
            or np.any((d_act != 0) & (d_act != 1))
        ):
            invalid_actions += 1

        # Track AHU off %
        is_wk = bool(obs[pol.now_col] > 0.5) if pol.now_col is not None else False
        ahu_runs = d_act[: pol.na]
        n_off = int(np.sum(ahu_runs == 0))
        ahu_off += n_off
        ahu_tot += pol.na
        if is_wk:
            wk_off += n_off
            wk_tot += pol.na

        step_out = env.step(action)
        if len(step_out) == 5:
            obs, rew, term, trunc, info = step_out
            done = term or trunc
        else:
            obs, rew, done, info = step_out

        tot_rew += float(rew)
        # Decompose reward from last reward response if available
        rr = getattr(env, "_last_reward_response", None)
        if rr is not None:
            w_p = float(rr.productivity_weight)
            w_e = float(rr.energy_cost_weight)
            w_c = float(rr.carbon_emission_weight)
            w_sum = max(1e-9, w_p + w_e + w_c)
            # Reconstruct exact split from reward info
            ri = env.building.reward_info
            # Approximate fast decomposition using `rew` + `rr`
            # Better: inspect `info` if present
            pass

        if isinstance(info, dict):
            # Some versions put components in info
            pass
        if done:
            break

    # Compute exact component decomposition using `env._reward_responses` if tracked, else re-derive cleanly:
    # Actually `env` doesn't store list; let's compute exact per-step components directly in a lightweight loop?
    # Wait: let's check `rr` inside the loop cleanly in `_run_one_job`!
    elapsed = time.perf_counter() - t0
    kps = abs(tot_rew) / max(1, steps)
    st = dict(pol.stats)
    return {
        "scenario": scenario,
        "tag": tag,
        "nz": int(pol.nz),
        "na": int(pol.na),
        "steps": int(steps),
        "kaggle_per_step": float(kps),
        "ahu_off_pct": 100.0 * ahu_off / max(1, ahu_tot),
        "wk_off_pct": 100.0 * wk_off / max(1, wk_tot),
        "guarded_steps": int(st.get("guarded_steps", 0)),
        "invalid_actions": int(invalid_actions),
        "elapsed_s": float(elapsed),
        "arr_cred": int(st.get("v7_arr_partial_credited", 0)),
        "dep_cred": int(st.get("v7_dep_partial_credited", 0)) + int(st.get("departures_credited", 0)),
        "v4_dep_cred": int(st.get("departures_credited", 0)),
        "v7_dep_cred": int(st.get("v7_dep_partial_credited", 0)),
        "rel_z": int(st.get("v7_bayes_released_zone_steps", 0)),
        "morn_z": int(st.get("v7_morning_relax_zone_steps", 0)),
        "jit_sv": int(st.get("v7_jit_ahu_steps_saved", 0)),
        "emp_ahu": int(st.get("v7_empty_ahu_gated_steps", 0)),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=("step0", "step1", "full8"), default="step1")
    p.add_argument("--steps", type=int, default=2880)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--specs-json", type=str, default=None)
    p.add_argument("--out-txt", type=str, default=None)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()

    if args.specs_json:
        specs = json.loads(Path(args.specs_json).read_text(encoding="utf-8"))
    elif args.preset == "step0":
        specs = {k: DEFAULT_SPECS[k] for k in ("V4_CORE", "V7_ZERO")}
    else:
        specs = {k: DEFAULT_SPECS[k] for k in ("V4_CORE", "V7_BAYES", "V7_GRAPH_BAYES", "V7_JIT", "V7_ALL")}

    if args.preset == "step0":
        scenarios = STEP0_SCENARIOS
    elif args.preset == "full8":
        scenarios = EXTENDED_8_SCENARIOS
    else:
        scenarios = KEY_4_SCENARIOS

    tags = list(specs.keys())
    jobs = [(sc, tag, specs[tag], args.steps, 0.0) for sc in scenarios for tag in tags]

    t0 = time.time()
    results: dict[tuple[str, str], dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        futs = {ex.submit(_run_one_job, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results[(r["scenario"], r["tag"])] = r
            print(
                f"  done {r['scenario']:28s} | {r['tag']:15s} | kps={r['kaggle_per_step']:.6f} | "
                f"WkOff={r['wk_off_pct']:4.1f}% | arr={r['arr_cred']:3d} dep={r['v7_dep_cred']:3d}(v4={r['v4_dep_cred']:3d}) "
                f"relZ={r['rel_z']:5d} mrnZ={r['morn_z']:5d} jit={r['jit_sv']:3d} empA={r['emp_ahu']:3d} | "
                f"grd={r['guarded_steps']} inv={r['invalid_actions']} ({r['elapsed_s']:.1f}s)",
                flush=True,
            )

    wall = time.time() - t0
    lines: list[str] = []
    lines.append("=" * 130)
    lines.append(f"V7 MODULAR BENCHMARK — {args.steps} STEPS ({args.steps/288.0:.1f} DAYS) | {len(scenarios)} SCENARIOS | WALL {wall:.1f}s")
    lines.append("=" * 130)
    base_tag = tags[0]
    hdr = f"{'Scenario':28s} | {'Z':>3s} | " + " | ".join(f"{t:>12s}" for t in tags) + " | " + " | ".join(f"{t+'%':>10s}" for t in tags[1:])
    lines.append(hdr)
    lines.append("-" * len(hdr))

    means: dict[str, float] = {t: 0.0 for t in tags}
    for sc in scenarios:
        nz = results[(sc, base_tag)]["nz"]
        b_val = results[(sc, base_tag)]["kaggle_per_step"]
        vals_str = " | ".join(f"{results[(sc, t)]['kaggle_per_step']:12.6f}" for t in tags)
        pcts_str = " | ".join(f"{100.0*(results[(sc, t)]['kaggle_per_step']-b_val)/max(b_val,1e-9):+9.3f}%" for t in tags[1:])
        lines.append(f"{sc:28s} | {nz:3d} | {vals_str} | {pcts_str}")
        for t in tags:
            means[t] += results[(sc, t)]["kaggle_per_step"] / len(scenarios)

    lines.append("-" * len(hdr))
    b_mean = means[base_tag]
    m_vals = " | ".join(f"{means[t]:12.6f}" for t in tags)
    m_pcts = " | ".join(f"{100.0*(means[t]-b_mean)/max(b_mean,1e-9):+9.3f}%" for t in tags[1:])
    lines.append(f"{'MEAN (' + str(len(scenarios)) + ' SCENARIOS)':28s} | {len(scenarios):3d} | {m_vals} | {m_pcts}")
    lines.append("=" * 130)

    report = "\n".join(lines)
    print("\n" + report)
    if args.out_txt:
        Path(args.out_txt).write_text(report, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps({"steps": args.steps, "wall_s": wall, "means": means, "rows": list(results.values())}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
