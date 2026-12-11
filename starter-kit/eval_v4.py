#!/usr/bin/env python3
"""Modular Ablation & 8-Scenario Extended Benchmark Evaluator for V4 (`eval_v4.py`).

Evaluates and compares in Kaggle Leaderboard units (`|reward|/step`, lower is better):
  1. `v2_5`    : `RefinedBreakthroughPolicy` (`my_policy_v2_5.py`, unmodified baseline)
  2. `v4_core` : `BreakthroughV4Policy` (`#3 GenFix + #5 Pump/Boiler/U + #2 PreCool`, `#1/#4 OFF`)
  3. `v4_full` : `BreakthroughV4Policy` (`#3 + #5 + #2 + #1 + #4`, full V4)

Across the 8-scenario stratified benchmark spanning all 6 training buildings and
all 5 climate regimes (including `45.6 C` Phoenix summer, `-42 C` Fairbanks winter,
24/7 tropical Singapore, and leaky `U=2.08` `building_train_7/atlanta_8`).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v2 import BreakthroughPhysicsPolicy  # noqa: E402
from my_policy_v2_5 import RefinedBreakthroughPolicy  # noqa: E402
from my_policy_v4 import BreakthroughV4Policy  # noqa: E402
from smart_buildings.evaluate import (  # noqa: E402
    DEFAULT_SCENARIOS_DIR,
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.utils import conversion_utils  # noqa: E402

# Order heaviest zone-counts first so parallel worker queues pack with zero tail idle time
EXTENDED_8_SCENARIOS = [
    ("building_train_2", "denver_8"),      # 85z, 9 AHU, U=1.68, occ=2 (Cold-Swing Nov)
    ("building_train_5", "singapore_4"),   # 79z, 8 AHU, U=1.59, occ=2 (Tropical 24/7 Cooling)
    ("building_train_4", "phoenix_8"),     # 54z, 6 AHU, U=1.18, occ=1 (Desert Autumn)
    ("building_train_1", "fairbanks_1"),   # 39z, 4 AHU, U=1.30, occ=2 (-42.0C Jan Deep Freeze)
    ("building_train_1", "atlanta_2"),     # 39z, 4 AHU, U=1.30, occ=2 (Temperate Spring)
    ("building_train_7", "atlanta_8"),     # 36z, 4 AHU, U=2.08, occ=1 (Leakiest Envelope Nov)
    ("building_train_8", "phoenix_4"),     # 30z, 3 AHU, U=1.50, occ=2 (45.6C Summer Desert)
    ("building_train_8", "fairbanks_8"),   # 30z, 3 AHU, U=1.50, occ=2 (Subarctic Oct/Nov)
]

DISPLAY_ORDER = [
    "building_train_1/atlanta_2",
    "building_train_2/denver_8",
    "building_train_8/fairbanks_8",
    "building_train_4/phoenix_8",
    "building_train_8/phoenix_4",
    "building_train_1/fairbanks_1",
    "building_train_5/singapore_4",
    "building_train_7/atlanta_8",
]

ORIGINAL_4 = set(DISPLAY_ORDER[:4])
HEAVY_NEW_4 = set(DISPLAY_ORDER[4:])


def _policy_source_hash(policy_tag: str) -> str:
    if policy_tag == "v2":
        fname = "my_policy_v2.py"
    elif policy_tag == "v2_5":
        fname = "my_policy_v2_5.py"
    else:
        fname = "my_policy_v4.py"
    target = PROJECT_ROOT / fname
    return hashlib.sha256(target.read_bytes()).hexdigest()[:16]


def _make_policy(policy_tag: str, meta: dict[str, Any], action_spec: Any) -> Any:
    if policy_tag == "v2":
        return BreakthroughPhysicsPolicy(meta, action_spec)
    if policy_tag == "v2_5":
        return RefinedBreakthroughPolicy(meta, action_spec)
    if policy_tag == "v4_zero":
        return BreakthroughV4Policy(
            meta, action_spec,
            enable_gen_fix=False, enable_pump_boiler_u=False, enable_precool=False, enable_occ_gating=False,
        )
    if policy_tag == "only_gen":
        return BreakthroughV4Policy(
            meta, action_spec,
            enable_gen_fix=True, enable_pump_boiler_u=False, enable_precool=False, enable_occ_gating=False,
        )
    if policy_tag == "only_pbu":
        return BreakthroughV4Policy(
            meta, action_spec,
            enable_gen_fix=False, enable_pump_boiler_u=True, enable_precool=False, enable_occ_gating=False,
        )
    if policy_tag == "only_pre":
        return BreakthroughV4Policy(
            meta, action_spec,
            enable_gen_fix=False, enable_pump_boiler_u=False, enable_precool=True, enable_occ_gating=False,
        )
    if policy_tag == "only_occ":
        return BreakthroughV4Policy(
            meta, action_spec,
            enable_gen_fix=False, enable_pump_boiler_u=False, enable_precool=False, enable_occ_gating=True,
        )
    if policy_tag == "v4_core":
        return BreakthroughV4Policy(
            meta,
            action_spec,
            enable_gen_fix=True,
            enable_pump_boiler_u=True,
            enable_precool=True,
            enable_occ_gating=False,
        )
    if policy_tag == "v4_no_precool":
        return BreakthroughV4Policy(
            meta,
            action_spec,
            enable_gen_fix=True,
            enable_pump_boiler_u=True,
            enable_precool=False,
            enable_occ_gating=False,
        )
    if policy_tag == "v4_full":
        return BreakthroughV4Policy(
            meta,
            action_spec,
            enable_gen_fix=True,
            enable_pump_boiler_u=True,
            enable_precool=True,
            enable_occ_gating=True,
        )
    raise ValueError(f"Unknown policy_tag: {policy_tag}")


def _run_one(args: tuple[str, str, str, int, float]) -> dict[str, Any]:
    policy_tag, building, weather, num_steps, occ_norm = args
    t0 = time.time()
    scenario_dir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / building / weather
    gin_path = scenario_dir / "config.gin"
    if not gin_path.exists():
        raise FileNotFoundError(f"Missing config.gin: {gin_path}")

    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    if occ_norm > 0.0:
        env.occupancy_normalization_constant = float(occ_norm)
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    policy = _make_policy(policy_tag, meta, action_spec)

    obs, _ = env.reset()
    rf = env.reward_function
    wp = float(rf._productivity_weight)
    we = float(rf._energy_cost_weight)
    wc = float(rf._carbon_emission_weight)
    w_sum = wp + we + wc

    total_reward = 0.0
    loss_prod = 0.0
    loss_elec_cost = 0.0
    loss_gas_cost = 0.0
    loss_carbon_elec = 0.0
    loss_carbon_gas = 0.0

    kwh_fan = 0.0
    kwh_chiller = 0.0
    kwh_pump = 0.0
    kwh_gas = 0.0

    ahu_total_steps = 0
    ahu_off_steps = 0
    ahu_comfort_total = 0
    ahu_comfort_off = 0
    pure_inf_seconds = 0.0
    steps_run = 0

    for _ in range(num_steps):
        hour, _ = policy._clock(obs)
        now_comfort = (
            bool(obs[policy.now_col] > 0.5)
            if policy.now_col is not None
            else (policy.day_start <= hour < policy.day_end)
        )
        t_inf0 = time.perf_counter()
        raw_action = policy.get_action(obs)
        pure_inf_seconds += time.perf_counter() - t_inf0
        steps_run += 1

        action = validate_action(raw_action, action_spec)
        disc_ahus = action["discrete_action"][: policy.na]
        n_off = int(np.sum(disc_ahus == 0))
        ahu_total_steps += policy.na
        ahu_off_steps += n_off
        if now_comfort:
            ahu_comfort_total += policy.na
            ahu_comfort_off += n_off

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)

        reward_info, reward_resp = env.get_reward_info_and_response()
        start_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.start_timestamp)
        end_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.end_timestamp)
        step_dt = (end_ts - start_ts).total_seconds()

        p_fan = 0.0
        p_chiller = 0.0
        for ah_info in reward_info.air_handler_reward_infos.values():
            p_fan += float(ah_info.blower_electrical_energy_rate)
            p_chiller += abs(float(ah_info.air_conditioning_electrical_energy_rate))
        p_pump = 0.0
        p_gas = 0.0
        for b_info in reward_info.boiler_reward_infos.values():
            p_pump += float(b_info.pump_electrical_energy_rate)
            p_gas += float(b_info.natural_gas_heating_energy_rate)
        p_elec = p_fan + p_chiller + p_pump

        kwh_fan += p_fan * step_dt / 3.6e6
        kwh_chiller += p_chiller * step_dt / 3.6e6
        kwh_pump += p_pump * step_dt / 3.6e6
        kwh_gas += p_gas * step_dt / 3.6e6

        c_elec = float(rf._electricity_energy_cost.cost(start_ts, end_ts, p_elec))
        c_gas = float(rf._natural_gas_energy_cost.cost(start_ts, end_ts, p_gas))
        c_max = float(
            rf._electricity_energy_cost.cost(start_ts, end_ts, rf._max_electricity_rate)
            + rf._natural_gas_energy_cost.cost(start_ts, end_ts, rf._max_natural_gas_rate)
        )
        g_elec = float(rf._electricity_energy_cost.carbon(start_ts, end_ts, p_elec))
        g_gas = float(rf._natural_gas_energy_cost.carbon(start_ts, end_ts, p_gas))
        g_max = float(
            rf._electricity_energy_cost.carbon(start_ts, end_ts, rf._max_electricity_rate)
            + rf._natural_gas_energy_cost.carbon(start_ts, end_ts, rf._max_natural_gas_rate)
        )

        loss_prod += (-float(reward_resp.normalized_productivity_regret)) * wp / w_sum
        loss_elec_cost += (c_elec / c_max if c_max > 0 else 0.0) * we / w_sum
        loss_gas_cost += (c_gas / c_max if c_max > 0 else 0.0) * we / w_sum
        loss_carbon_elec += (g_elec / g_max if g_max > 0 else 0.0) * wc / w_sum
        loss_carbon_gas += (g_gas / g_max if g_max > 0 else 0.0) * wc / w_sum

        if terminated or truncated:
            break

    denom = max(1, steps_run)
    loss_total = -total_reward
    loss_carbon = loss_carbon_elec + loss_carbon_gas
    diag = policy.experiment_diagnostics() if hasattr(policy, "experiment_diagnostics") else {}
    return {
        "policy": policy_tag,
        "source_hash": _policy_source_hash(policy_tag),
        "scenario": f"{building}/{weather}",
        "nz": policy.nz,
        "na": policy.na,
        "steps": steps_run,
        "occ_norm": occ_norm,
        "elapsed_s": time.time() - t0,
        "ms_per_step_worker": 1000.0 * pure_inf_seconds / denom,
        "total_reward": total_reward,
        "kaggle_per_step": loss_total / denom,
        "prod_per_step": loss_prod / denom,
        "elec_per_step": loss_elec_cost / denom,
        "gas_per_step": loss_gas_cost / denom,
        "carbon_per_step": loss_carbon / denom,
        "loss_prod": loss_prod,
        "loss_elec_cost": loss_elec_cost,
        "loss_gas_cost": loss_gas_cost,
        "loss_carbon": loss_carbon,
        "kwh_fan": kwh_fan,
        "kwh_chiller": kwh_chiller,
        "kwh_pump": kwh_pump,
        "kwh_gas": kwh_gas,
        "ahu_off_pct": 100.0 * ahu_off_steps / max(1, ahu_total_steps),
        "ahu_comfort_off_pct": 100.0 * ahu_comfort_off / max(1, ahu_comfort_total),
        "guarded_steps": int(policy.stats.get("guarded_steps", 0)),
        "policy_stats": dict(policy.stats),
        "diagnostics": diag,
    }


def _measure_uncontended_85z_latency(policies: list[str], steps: int = 288) -> dict[str, float]:
    """Single-process uncontended inference latency (ms/step) on 85-zone denver_8."""
    scenario_dir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / "building_train_2" / "denver_8"
    env = load_hybrid_environment(scenario_dir / "config.gin")
    env.metrics_path = None
    meta = create_building_meta_data(env, scenario_dir)
    spec = env.action_spec()
    obs0, _ = env.reset()

    out: dict[str, float] = {}
    for ptag in policies:
        pol = _make_policy(ptag, meta, spec)
        # Warmup 5 steps, then time `steps` pure `get_action` calls on real trajectories
        obs = obs0.copy()
        for _ in range(6):
            pol.get_action(obs)
        pol.reset()
        t0 = time.perf_counter()
        for k in range(steps):
            # Vary clock & minor sensor jitter realistically without stepping simulator
            obs_step = obs.copy()
            if "hod_sin_000" in pol.col and "hod_cos_000" in pol.col:
                ang = 2.0 * np.pi * ((6.0 + k / 12.0) % 24.0) / 24.0
                obs_step[pol.col["hod_sin_000"]] = np.sin(ang)
                obs_step[pol.col["hod_cos_000"]] = np.cos(ang)
            pol.get_action(obs_step)
        out[ptag] = 1000.0 * (time.perf_counter() - t0) / steps
    return out


def format_report(
    by_pol: dict[str, dict[str, dict[str, Any]]],
    policies: list[str],
    num_steps: int,
    wall_s: float,
    uncontended_ms: dict[str, float],
) -> str:
    lines: list[str] = []
    lines.append("=" * 124)
    lines.append(
        f"V4 MODULAR ABLATION BENCHMARK — {num_steps} STEPS ({num_steps / 288.0:.1f} DAYS) | 8 STRATIFIED SCENARIOS | WALL {wall_s:.1f}s"
    )
    lines.append("Units: Kaggle Leaderboard `|reward|/step` (LOWER IS BETTER; e.g. 0.009460)")
    lines.append("=" * 124)

    has_v2 = "v2" in by_pol
    has_v25 = "v2_5" in by_pol
    has_core = "v4_core" in by_pol
    has_full = "v4_full" in by_pol

    hdr = f"{'Scenario':28s} | {'Zones':>5s}"
    for p in policies:
        hdr += f" | {p.upper():>10s}"
    if has_v2 and has_core:
        hdr += f" | {'Core vs V2':>11s}"
    if has_v2 and has_full:
        hdr += f" | {'Full vs V2':>11s}"
    if has_v25 and has_full:
        hdr += f" | {'Full vs V2.5':>12s}"
    if has_core and has_full:
        hdr += f" | {'Full vs Core':>12s}"
    lines.append(hdr)
    lines.append("-" * 136)

    for sc in DISPLAY_ORDER:
        ref_item = next((by_pol[p][sc] for p in policies if sc in by_pol[p]), None)
        if ref_item is None:
            continue
        row = f"{sc:28s} | {ref_item['nz']:5d}"
        for p in policies:
            val = by_pol[p][sc]["kaggle_per_step"]
            row += f" | {val:10.6f}"
        if has_v2 and has_core:
            base = by_pol["v2"][sc]["kaggle_per_step"]
            core = by_pol["v4_core"][sc]["kaggle_per_step"]
            pct = 100.0 * (core - base) / max(base, 1e-9)
            row += f" | {pct:+10.2f}%"
        if has_v2 and has_full:
            base = by_pol["v2"][sc]["kaggle_per_step"]
            full = by_pol["v4_full"][sc]["kaggle_per_step"]
            pct = 100.0 * (full - base) / max(base, 1e-9)
            row += f" | {pct:+10.2f}%"
        if has_v25 and has_full:
            base = by_pol["v2_5"][sc]["kaggle_per_step"]
            full = by_pol["v4_full"][sc]["kaggle_per_step"]
            pct = 100.0 * (full - base) / max(base, 1e-9)
            row += f" | {pct:+11.2f}%"
        if has_core and has_full:
            core = by_pol["v4_core"][sc]["kaggle_per_step"]
            full = by_pol["v4_full"][sc]["kaggle_per_step"]
            pct = 100.0 * (full - core) / max(core, 1e-9)
            row += f" | {pct:+11.2f}%"
        lines.append(row)

    lines.append("-" * 136)
    for subset_name, subset_set in [
        ("MEAN (Original 4 Local)", ORIGINAL_4),
        ("MEAN (Heavy/Unseen 4)", HEAVY_NEW_4),
        ("MEAN (ALL 8 SCENARIOS)", set(DISPLAY_ORDER)),
    ]:
        valid_scs = [s for s in DISPLAY_ORDER if s in subset_set and all(s in by_pol[p] for p in policies)]
        if not valid_scs:
            continue
        row = f"{subset_name:28s} | {len(valid_scs):5d}"
        means = {p: float(np.mean([by_pol[p][s]["kaggle_per_step"] for s in valid_scs])) for p in policies}
        for p in policies:
            row += f" | {means[p]:10.6f}"
        if has_v2 and has_core:
            pct = 100.0 * (means["v4_core"] - means["v2"]) / max(means["v2"], 1e-9)
            row += f" | {pct:+10.2f}%"
        if has_v2 and has_full:
            pct = 100.0 * (means["v4_full"] - means["v2"]) / max(means["v2"], 1e-9)
            row += f" | {pct:+10.2f}%"
        if has_v25 and has_full:
            pct = 100.0 * (means["v4_full"] - means["v2_5"]) / max(means["v2_5"], 1e-9)
            row += f" | {pct:+11.2f}%"
        if has_core and has_full:
            pct = 100.0 * (means["v4_full"] - means["v4_core"]) / max(means["v4_core"], 1e-9)
            row += f" | {pct:+11.2f}%"
        lines.append(row)
    lines.append("=" * 124)

    lines.append("")
    lines.append("PER-SCENARIO COMPONENT BREAKDOWN (`|reward|/step x 10^3`, i.e. milli-reward/step) & DIAGNOSTICS:")
    lines.append(
        f"{'Scenario':26s} | {'Policy':8s} | {'Total*1e3':>9s} | {'Comfort':>8s} | {'ElecCost':>8s} | "
        f"{'GasCost':>8s} | {'Carbon':>8s} | {'Off%':>5s} | {'WkOff%':>6s} | {'PreC':>4s} | {'Rel+1p':>7s} | {'Guard':>5s}"
    )
    lines.append("-" * 124)
    for sc in DISPLAY_ORDER:
        if not all(sc in by_pol[p] for p in policies):
            continue
        for p in policies:
            r = by_pol[p][sc]
            st = r["policy_stats"]
            rel_tot = int(st.get("released_zone_steps", 0)) + int(st.get("single_released_zone_steps", 0))
            prec = int(st.get("precool_ahu_steps", 0))
            lines.append(
                f"{sc:26s} | {p.upper():8s} | {1e3 * r['kaggle_per_step']:9.4f} | "
                f"{1e3 * r['prod_per_step']:8.4f} | {1e3 * r['elec_per_step']:8.4f} | "
                f"{1e3 * r['gas_per_step']:8.4f} | {1e3 * r['carbon_per_step']:8.4f} | "
                f"{r['ahu_off_pct']:5.1f} | {r['ahu_comfort_off_pct']:6.1f} | {prec:4d} | "
                f"{rel_tot:7d} | {r['guarded_steps']:5d}"
            )
        lines.append("-" * 124)

    lines.append("")
    lines.append("SAFETY & LATENCY SUMMARY (85-Zone `building_train_2/denver_8`):")
    for p in policies:
        tot_guard = sum(by_pol[p][s]["guarded_steps"] for s in by_pol[p])
        u_ms = uncontended_ms.get(p, 0.0)
        w_ms = by_pol[p].get("building_train_2/denver_8", {}).get("ms_per_step_worker", 0.0)
        lines.append(
            f"  - {p.upper():8s}: total_guarded_steps = {tot_guard} | "
            f"85z uncontended single-process = {u_ms:.2f} ms/step (12-worker contended = {w_ms:.2f} ms/step)"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2880)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--policies", type=str, default="v2_5,v4_core,v4_full")
    parser.add_argument("--scenarios", type=str, default="", help="Optional comma-separated weather or bldg/weather filter")
    parser.add_argument("--occ-norm", type=float, default=0.0)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--cache-out", type=str, default="v4_eval_cache.json")
    parser.add_argument("--out", type=str, default="v4_ablation_2880_report.txt")
    parser.add_argument("--json-out", type=str, default="v4_ablation_2880_report.json")
    args = parser.parse_args()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    cache_path = PROJECT_ROOT / args.cache_out
    cache: dict[str, dict[str, Any]] = {}
    if not args.no_cache and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    t0 = time.time()
    by_pol: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in policies}
    pending_jobs: list[tuple[str, str, str, int, float]] = []

    sc_filter = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    # Schedule across scenarios (heaviest first) so all worker slots stay saturated
    for b, w in EXTENDED_8_SCENARIOS:
        sc = f"{b}/{w}"
        if sc_filter and not any(f in sc for f in sc_filter):
            continue
        for p in policies:
            shash = _policy_source_hash(p)
            ckey = f"{p}|{shash}|{sc}|{args.steps}|{args.occ_norm:.1f}"
            if not args.no_cache and ckey in cache:
                by_pol[p][sc] = cache[ckey]
                print(
                    f"  [cached] {p.upper():8s} | {sc:28s} | |R|/step={cache[ckey]['kaggle_per_step']:.6f}",
                    flush=True,
                )
            else:
                pending_jobs.append((p, b, w, args.steps, args.occ_norm))

    print(
        f"Running {len(pending_jobs)} simulation jobs ({args.steps} steps, workers={args.workers})...",
        flush=True,
    )
    if pending_jobs:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run_one, job): job for job in pending_jobs}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                p = res["policy"]
                sc = res["scenario"]
                by_pol[p][sc] = res
                ckey = f"{p}|{res['source_hash']}|{sc}|{args.steps}|{args.occ_norm:.1f}"
                cache[ckey] = res
                cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
                print(
                    f"  [done]   {p.upper():8s} | {sc:28s} | |R|/step={res['kaggle_per_step']:.6f} "
                    f"(prod={1e3*res['prod_per_step']:.3f}m, elec={1e3*res['elec_per_step']:.3f}m, "
                    f"gas={1e3*res['gas_per_step']:.3f}m, carb={1e3*res['carbon_per_step']:.3f}m) "
                    f"| guard={res['guarded_steps']} | {res['elapsed_s']:.1f}s",
                    flush=True,
                )

    uncontended_ms = _measure_uncontended_85z_latency(policies, steps=288)
    wall_s = time.time() - t0
    report = format_report(by_pol, policies, args.steps, wall_s, uncontended_ms)
    print("\n" + report, flush=True)

    (PROJECT_ROOT / args.out).write_text(report, encoding="utf-8")
    (PROJECT_ROOT / args.json_out).write_text(
        json.dumps(
            {
                "steps": args.steps,
                "wall_s": wall_s,
                "uncontended_85z_ms_per_step": uncontended_ms,
                "results": by_pol,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
