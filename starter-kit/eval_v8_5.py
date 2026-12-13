#!/usr/bin/env python3
"""Parallel Modular Ablation & Full-Month Benchmark for BreakthroughV85Policy (`eval_v8_5.py`)."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import argparse
import concurrent.futures
import gc
import json
import multiprocessing as mp
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v7 import BreakthroughV7Policy  # noqa: E402
from my_policy_v8 import BreakthroughV8Policy  # noqa: E402
from my_policy_v8_5 import BreakthroughV85Policy  # noqa: E402

VAL_8_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_2", "denver_8"),
    ("building_train_5", "singapore_4"),
    ("building_train_4", "phoenix_8"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_1", "atlanta_2"),
    ("building_train_7", "atlanta_8"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_8", "phoenix_4"),
)


def _parse_gin_int(gin_path: Path, pattern: str, default: int) -> int:
    try:
        text = gin_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(pattern, text)
        if m:
            return int(m.group(1))
    except OSError:
        pass
    return default


def build_config_registry() -> dict[str, dict[str, Any]]:
    cloud_npz = str(PROJECT_ROOT / "best_v8_params_kaggle.npz")
    local_npz = str(PROJECT_ROOT / "best_v8_params.npz")
    ens_npz = str(PROJECT_ROOT / "best_v8_params_ensemble.npz")

    all_off = {
        "enable_lag_aligned_graph": False,
        "enable_verified_1p_release": False,
        "enable_selective_pahu_jit": False,
        "enable_two_pass_shared_pump": False,
        "enable_convex_preheat_glide": False,
    }
    return {
        "V7_EXACT": {
            "cls": "v7",
            "kwargs": {
                "enable_graph_obs": True,
                "enable_bayes_occ": True,
                "occ_strict_precision": True,
                "enable_per_ahu_jit": False,
                "enable_empty_ahu_gate": False,
            },
        },
        "V8_CLOUD": {"cls": "v8", "kwargs": {"weights_npz_path": cloud_npz}},
        "V8_LOCAL": {"cls": "v8", "kwargs": {"weights_npz_path": local_npz}},
        "V8_ENS": {"cls": "v8", "kwargs": {"weights_npz_path": ens_npz}},
        "V85_ZERO_ENS": {"cls": "v85", "kwargs": {"weights_npz_path": ens_npz, **all_off}},
        "V85_M1_GRAPH": {
            "cls": "v85",
            "kwargs": {"weights_npz_path": ens_npz, **all_off, "enable_lag_aligned_graph": True},
        },
        "V85_M2_1PREL": {
            "cls": "v85",
            "kwargs": {"weights_npz_path": ens_npz, **all_off, "enable_verified_1p_release": True},
        },
        "V85_M3_PAHU": {
            "cls": "v85",
            "kwargs": {"weights_npz_path": ens_npz, **all_off, "enable_selective_pahu_jit": True},
        },
        "V85_M4_PUMP": {
            "cls": "v85",
            "kwargs": {"weights_npz_path": ens_npz, **all_off, "enable_two_pass_shared_pump": True},
        },
        "V85_M5_GLIDE": {
            "cls": "v85",
            "kwargs": {"weights_npz_path": ens_npz, **all_off, "enable_convex_preheat_glide": True},
        },
        "V85_CORE": {
            "cls": "v85",
            "kwargs": {
                "weights_npz_path": cloud_npz,
                "enable_lag_aligned_graph": False,
                "enable_verified_1p_release": False,
                "enable_selective_pahu_jit": True,
                "pahu_min_ahus": 8,
                "enable_two_pass_shared_pump": True,
                "enable_convex_preheat": False,
                "enable_convex_preheat_glide": False,
            },
        },
        "V85_CONVEX": {
            "cls": "v85",
            "kwargs": {
                "weights_npz_path": cloud_npz,
                "enable_lag_aligned_graph": True,
                "enable_verified_1p_release": False,
                "enable_selective_pahu_jit": True,
                "pahu_min_ahus": 8,
                "enable_two_pass_shared_pump": True,
                "enable_convex_preheat": True,
                "enable_convex_preheat_glide": False,
            },
        },
    }


def _eval_scenario_configs(task: tuple[str, str, list[str], int]) -> list[dict[str, Any]]:
    building, weather, cfg_names, max_steps = task
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )
    from smart_buildings.smart_control.simulator.stochastic_convection_simulator import (
        _seed_kernel_rng,
    )

    try:
        import numba
        numba.set_num_threads(1)
    except Exception:
        pass

    sc_key = f"{building}/{weather}"
    sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / building / weather
    gin_path = sc_dir / "config.gin"
    conv_seed = _parse_gin_int(gin_path, r"StochasticConvectionSimulator\.seed\s*=\s*(\d+)", 5)
    occ_seed = _parse_gin_int(gin_path, r"RandomizedArrivalDepartureOccupancy\.seed\s*=\s*(\d+)", 17321)

    cwd_before = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        env = load_hybrid_environment(gin_path)
    finally:
        os.chdir(cwd_before)

    env.metrics_path = None
    env.occupancy_normalization_constant = 0.0
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()
    reg = build_config_registry()

    results: list[dict[str, Any]] = []
    for cname in cfg_names:
        cdef = reg[cname]
        if cdef["cls"] == "v7":
            pol = BreakthroughV7Policy(meta, spec, **cdef["kwargs"])
        elif cdef["cls"] == "v8":
            pol = BreakthroughV8Policy(meta, spec, **cdef["kwargs"])
        else:
            pol = BreakthroughV85Policy(meta, spec, **cdef["kwargs"])

        # Exact deterministic seed reset for every config on the loaded building
        random.seed(conv_seed)
        _seed_kernel_rng(conv_seed)
        occ = getattr(env.building, "_occupancy", None)
        if occ is not None:
            if hasattr(occ, "_random_state"):
                occ._random_state = np.random.RandomState(occ_seed)
            if hasattr(occ, "_zone_occupants"):
                occ._zone_occupants = {}
            if hasattr(occ, "_occupancy_cache_key"):
                occ._occupancy_cache_key = None
            if hasattr(occ, "_occupancy_cache"):
                occ._occupancy_cache = {}

        res = env.reset()
        obs = res[0] if isinstance(res, tuple) else res
        pol.reset()

        t0 = time.perf_counter()
        tot_rew = 0.0
        steps_done = 0
        pol_sec = 0.0
        while steps_done < max_steps:
            tp0 = time.perf_counter()
            act = pol.get_action(obs)
            pol_sec += time.perf_counter() - tp0
            if steps_done == 0:
                act = validate_action(act, spec)
            obs, rew, term, trunc, _ = env.step(act)
            tot_rew += float(rew)
            steps_done += 1
            if term or trunc:
                break

        wall_s = time.perf_counter() - t0
        results.append({
            "config": cname,
            "scenario": sc_key,
            "zones": int(pol.nz),
            "ahus": int(pol.na),
            "steps": steps_done,
            "kaggle_per_step": abs(tot_rew) / max(1, steps_done),
            "guarded_steps": int(pol.stats.get("guarded_steps", 0)),
            "policy_ms_per_step": round(1000.0 * pol_sec / max(1, steps_done), 4),
            "wall_s": round(wall_s, 2),
            "stats": {
                k: int(pol.stats.get(k, 0))
                for k in (
                    "v85_partial_dep_credited",
                    "v85_verified_1p_released_steps",
                    "v85_pahu_jit_saved_steps",
                    "v85_shared_pump_reopt_steps",
                    "v85_tank_glide_steps",
                )
            },
        })

    try:
        if hasattr(env, "close"):
            env.close()
    except Exception:
        pass
    try:
        import gin
        gin.clear_config()
    except Exception:
        pass
    gc.collect()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs",
        type=str,
        default="V7_EXACT,V8_CLOUD,V8_ENS,V85_M1_GRAPH,V85_M2_1PREL,V85_M3_PAHU,V85_M4_PUMP,V85_M5_GLIDE",
    )
    parser.add_argument("--steps", type=int, default=1440)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-configs", type=int, default=3, help="Configs per worker task chunk.")
    parser.add_argument("--out-prefix", type=str, default="v8_5_ablation")
    args = parser.parse_args()

    cfg_names = [c.strip() for c in args.configs.split(",") if c.strip()]
    tasks: list[tuple[str, str, list[str], int]] = []
    csz = max(1, int(args.chunk_configs))
    for b, w in VAL_8_SCENARIOS:
        for i in range(0, len(cfg_names), csz):
            tasks.append((b, w, cfg_names[i : i + csz], int(args.steps)))

    print(
        f"[V8.5-EVAL] Running {len(cfg_names)} configs x {len(VAL_8_SCENARIOS)} scenarios x {args.steps} steps "
        f"({len(tasks)} chunks across {args.workers} workers)...",
        flush=True,
    )
    t_all = time.perf_counter()
    mp_ctx = mp.get_context("spawn")
    all_rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(args.workers), mp_context=mp_ctx) as ex:
        futs = [ex.submit(_eval_scenario_configs, t) for t in tasks]
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            chunk_res = fut.result()
            all_rows.extend(chunk_res)
            done_n += 1
            print(
                f"  [{done_n:02d}/{len(tasks):02d}] finished {chunk_res[0]['scenario']} "
                f"({[r['config'] for r in chunk_res]})",
                flush=True,
            )

    dt_all = time.perf_counter() - t_all

    # Organize table: rows = scenarios, cols = cfg_names
    by_cfg_sc: dict[str, dict[str, dict[str, Any]]] = {c: {} for c in cfg_names}
    for r in all_rows:
        by_cfg_sc[r["config"]][r["scenario"]] = r

    ref_cfg = "V8_CLOUD" if "V8_CLOUD" in by_cfg_sc else ("V8_ENS" if "V8_ENS" in by_cfg_sc else cfg_names[0])
    sc_order = [f"{b}/{w}" for b, w in sorted(VAL_8_SCENARIOS)]

    lines: list[str] = []
    lines.append("=" * (32 + 16 * len(cfg_names)))
    lines.append(f"V8.5 MODULAR ABLATION — {args.steps} STEPS | WALL {dt_all:.1f}s | REF = {ref_cfg}")
    lines.append("=" * (32 + 16 * len(cfg_names)))
    hdr = f"{'Scenario':<28} |" + "".join(f" {c:>13} |" for c in cfg_names)
    lines.append(hdr)
    lines.append("-" * len(hdr))

    for sc in sc_order:
        row_s = f"{sc:<28} |"
        for c in cfg_names:
            val = by_cfg_sc[c][sc]["kaggle_per_step"]
            row_s += f" {val:13.6f} |"
        lines.append(row_s)

    lines.append("-" * len(hdr))
    mean_s = f"{'MEAN KAGGLE / STEP':<28} |"
    rel_mean_s = f"{'MEAN % vs ' + ref_cfg:<28} |"
    raw_rel_s = f"{'RAW  % vs ' + ref_cfg:<28} |"
    max_reg_s = f"{'MAX SCENARIO REG %':<28} |"
    guard_s = f"{'TOTAL GUARDED STEPS':<28} |"

    ref_vals = np.array([by_cfg_sc[ref_cfg][sc]["kaggle_per_step"] for sc in sc_order], dtype=np.float64)
    for c in cfg_names:
        c_vals = np.array([by_cfg_sc[c][sc]["kaggle_per_step"] for sc in sc_order], dtype=np.float64)
        rels = 100.0 * (c_vals - ref_vals) / np.maximum(ref_vals, 1e-12)
        raw_r = 100.0 * (float(np.sum(c_vals)) - float(np.sum(ref_vals))) / max(float(np.sum(ref_vals)), 1e-12)
        tot_g = sum(int(by_cfg_sc[c][sc]["guarded_steps"]) for sc in sc_order)
        mean_s += f" {float(np.mean(c_vals)):13.6f} |"
        rel_mean_s += f" {float(np.mean(rels)):+12.3f}% |"
        raw_rel_s += f" {raw_r:+12.3f}% |"
        max_reg_s += f" {float(np.max(rels)):+12.3f}% |"
        guard_s += f" {tot_g:13d} |"

    lines.extend([mean_s, rel_mean_s, raw_rel_s, max_reg_s, guard_s])
    lines.append("=" * len(hdr))
    report_txt = "\n".join(lines)
    print("\n" + report_txt, flush=True)

    txt_path = PROJECT_ROOT / f"{args.out_prefix}_{args.steps}.txt"
    json_path = PROJECT_ROOT / f"{args.out_prefix}_{args.steps}.json"
    txt_path.write_text(report_txt + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps({"steps": int(args.steps), "wall_s": round(dt_all, 2), "rows": all_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"[SAVED] {txt_path} & {json_path}", flush=True)


if __name__ == "__main__":
    main()
