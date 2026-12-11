#!/usr/bin/env python3
"""Parallel Evaluator & Comparison Comparator for PulseWidthBreakthroughPolicy (V3).

Compares V3 (`my_policy_v3.py`) directly against V2 (`my_policy_v2.py`) and
cached V1/V2 8640-step benchmarks across the 4 multi-climate scenarios without
modifying `my_policy.py` or `my_policy_v2.py`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import argparse
import concurrent.futures
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v2 import BreakthroughPhysicsPolicy  # noqa: E402
from my_policy_v3 import PulseWidthBreakthroughPolicy  # noqa: E402
from smart_buildings.evaluate import (  # noqa: E402
    DEFAULT_SCENARIOS_DIR,
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.simulator import smart_device  # noqa: E402
from smart_buildings.smart_control.utils import constants, conversion_utils  # noqa: E402

TARGET_SCENARIOS = [
    ("building_train_1", "atlanta_2"),
    ("building_train_2", "denver_8"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_4", "phoenix_8"),
]


def _run_one(args: tuple[str, str, str, int]) -> dict[str, Any]:
    policy_tag, building, weather, num_steps = args
    t0 = time.time()
    scenario_dir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / building / weather
    gin_path = scenario_dir / "config.gin"
    if not gin_path.exists():
        raise FileNotFoundError(f"Missing config.gin: {gin_path}")

    env = load_hybrid_environment(gin_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    if policy_tag == "v3":
        policy = PulseWidthBreakthroughPolicy(meta, action_spec)
    elif policy_tag == "v2":
        policy = BreakthroughPhysicsPolicy(meta, action_spec)
    else:
        raise ValueError(f"Unknown policy_tag: {policy_tag}")

    obs, _ = env.reset()
    rf = env.reward_function
    sim = env.building.simulator
    hvac = sim._hvac
    ahus = hvac.air_handler._ahus
    vavs = hvac._vavs
    hws = hvac.hot_water_system

    ahu_vavs: dict[str, list[Any]] = {ahu.device_id(): [] for ahu in ahus}
    for vav in vavs.values():
        ahu_vavs[vav.air_handler.device_id()].append(vav)

    total_reward = 0.0
    loss_prod = 0.0
    loss_elec_cost = 0.0
    loss_gas_cost = 0.0
    loss_carbon_total = 0.0
    loss_carbon_elec = 0.0
    loss_carbon_gas = 0.0

    kwh_fan = 0.0
    kwh_chiller = 0.0
    kwh_pump = 0.0
    kwh_gas = 0.0

    win_loss = defaultdict(float)
    win_prod = defaultdict(float)

    sim_cr_steps = 0
    sim_cr_reward_loss = 0.0

    ahu_total_steps = 0
    ahu_off_steps = 0
    ahu_comfort_total_steps = 0
    ahu_comfort_off_steps = 0

    wp = float(rf._productivity_weight)
    we = float(rf._energy_cost_weight)
    wc = float(rf._carbon_emission_weight)
    w_sum = wp + we + wc

    for step_idx in range(num_steps):
        hour, day_idx = policy._clock(obs)
        now_comfort = (
            bool(obs[policy.now_col] > 0.5)
            if policy.now_col is not None
            else (policy.day_start <= hour < policy.day_end)
        )
        raw_action = policy.get_action(obs)
        action = validate_action(raw_action, action_spec)

        # Count AHU OFF steps directly from discrete actions (first na entries)
        disc_ahus = action["discrete_action"][: policy.na]
        n_off = int(np.sum(disc_ahus == 0))
        ahu_total_steps += policy.na
        ahu_off_steps += n_off
        if now_comfort:
            ahu_comfort_total_steps += policy.na
            ahu_comfort_off_steps += n_off

        obs, reward, terminated, truncated, _ = env.step(action)
        r_val = float(reward)
        total_reward += r_val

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

        step_prod_loss = (-float(reward_resp.normalized_productivity_regret)) * wp / w_sum
        step_elec_cost_loss = (c_elec / c_max if c_max > 0 else 0.0) * we / w_sum
        step_gas_cost_loss = (c_gas / c_max if c_max > 0 else 0.0) * we / w_sum
        step_carbon_elec_loss = (g_elec / g_max if g_max > 0 else 0.0) * wc / w_sum
        step_carbon_gas_loss = (g_gas / g_max if g_max > 0 else 0.0) * wc / w_sum

        loss_prod += step_prod_loss
        loss_elec_cost += step_elec_cost_loss
        loss_gas_cost += step_gas_cost_loss
        loss_carbon_elec += step_carbon_elec_loss
        loss_carbon_gas += step_carbon_gas_loss
        loss_carbon_total += step_carbon_elec_loss + step_carbon_gas_loss

        tot_occ = float(reward_resp.total_occupancy)
        if now_comfort:
            wkey = "3_work_leaving_or_empty" if (policy.leaving or tot_occ <= 0.0) else "2_work_occupied"
        else:
            wait = policy._hours_to_start(hour, day_idx)
            wkey = "1_morning_precond" if wait <= 3.0 else "4_off_hours_weekend"
        win_loss[wkey] += -r_val
        win_prod[wkey] += step_prod_loss

        if p_chiller > 10.0 and p_gas > 10.0:
            ambient_temp = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
            recirc_temps = sim._recirculation_temps(sim.building.get_zone_average_temps())
            step_had_cr = False
            elec_loss_per_w = (
                ((step_elec_cost_loss + step_carbon_elec_loss) / p_elec) if p_elec > 1e-9 else 0.0
            )
            gas_loss_per_w = (
                ((step_gas_cost_loss + step_carbon_gas_loss) / p_gas) if p_gas > 1e-9 else 0.0
            )
            for ahu in ahus:
                if ahu.run_command != smart_device.RunStatus.ON:
                    continue
                aid = ahu.device_id()
                r_temp = recirc_temps.get(aid, 295.0)
                cool_elec_w = abs(float(ahu.compute_cooling_electrical_energy_rate(r_temp, ambient_temp)))
                cool_therm_w = abs(float(ahu.compute_thermal_energy_rate(r_temp, ambient_temp)))
                if cool_therm_w <= 10.0:
                    continue
                supply_t = float(ahu.get_supply_air_temp(r_temp, ambient_temp))
                water_t = float(hws.supply_water_temperature_sensor)
                dp_bar = float(hws.differential_pressure_setpoint)
                reheat_w_ahu = 0.0
                if dp_bar > 0.0 and water_t > supply_t:
                    for vav in ahu_vavs[aid]:
                        valve = float(vav.reheat_valve_setting)
                        if valve > 1e-4:
                            kv_max = float(getattr(vav, "_reheat_max_water_flow_factor", 0.108))
                            q_w = kv_max * valve * (dp_bar ** 0.5) / 3600.0
                            c_water = constants.WATER_HEAT_CAPACITY * constants.WATER_DENSITY * q_w
                            q_air = float(vav.flow_rate_demand) * 1.2 * constants.AIR_HEAT_CAPACITY
                            max_air_heat = q_air * max(308.15 - supply_t, 0.0)
                            reheat_w_ahu += min(c_water * max(water_t - supply_t, 0.0), max_air_heat)
                if reheat_w_ahu > 10.0:
                    step_had_cr = True
                    sim_cr_reward_loss += cool_elec_w * elec_loss_per_w + reheat_w_ahu * gas_loss_per_w
            if step_had_cr:
                sim_cr_steps += 1

        if num_steps >= 2160 and (step_idx + 1) % 2160 == 0:
            print(
                f"  [{policy_tag}:{building}/{weather}] {step_idx + 1}/{num_steps} steps "
                f"(reward={total_reward:.3f}, prod={loss_prod:.3f}, ahu_off={100*ahu_off_steps/max(ahu_total_steps,1):.1f}%, "
                f"elapsed={time.time() - t0:.0f}s)",
                flush=True,
            )

        if terminated or truncated:
            break

    elapsed = time.time() - t0
    return {
        "policy": policy_tag,
        "scenario": f"{building}/{weather}",
        "steps": num_steps,
        "nz": policy.nz,
        "na": policy.na,
        "elapsed_s": elapsed,
        "total_reward": total_reward,
        "total_loss": -total_reward,
        "guarded_steps": int(policy.stats.get("guarded_steps", 0)),
        "ahu_off_pct": 100.0 * ahu_off_steps / max(ahu_total_steps, 1),
        "ahu_comfort_off_pct": 100.0 * ahu_comfort_off_steps / max(ahu_comfort_total_steps, 1),
        "ahu_off_steps": ahu_off_steps,
        "ahu_total_steps": ahu_total_steps,
        "components": {
            "prod_loss": loss_prod,
            "elec_cost_loss": loss_elec_cost,
            "gas_cost_loss": loss_gas_cost,
            "carbon_total_loss": loss_carbon_total,
            "carbon_elec_loss": loss_carbon_elec,
            "carbon_gas_loss": loss_carbon_gas,
        },
        "kwh": {
            "fan": kwh_fan,
            "chiller": kwh_chiller,
            "pump": kwh_pump,
            "gas": kwh_gas,
        },
        "windows": {
            k: {"loss": win_loss[k], "prod": win_prod[k]}
            for k in (
                "1_morning_precond",
                "2_work_occupied",
                "3_work_leaving_or_empty",
                "4_off_hours_weekend",
            )
        },
        "simultaneous_cr": {"steps": sim_cr_steps, "reward_loss": sim_cr_reward_loss},
        "policy_diag": policy.experiment_diagnostics() if hasattr(policy, "experiment_diagnostics") else {},
    }


def _v2_ahu_off_pct(r2: dict[str, Any]) -> float:
    if "ahu_off_pct" in r2:
        return float(r2["ahu_off_pct"])
    diag = r2.get("policy_diag", {})
    on_s = float(diag.get("v2_ahu_on_steps", 0))
    off_s = float(diag.get("v2_ahu_off_steps", 0))
    return 100.0 * off_s / max(on_s + off_s, 1.0)


def format_comparison(v3_results: list[dict[str, Any]], v2_results: list[dict[str, Any]]) -> str:
    v2_map = {r["scenario"]: r for r in v2_results}
    lines: list[str] = []
    steps = v3_results[0]["steps"] if v3_results else 0
    lines.append("=" * 116)
    lines.append(f"PULSE-WIDTH BREAKTHROUGH V3 vs BREAKTHROUGH V2 COMPARISON ({steps} steps)")
    lines.append("=" * 116)

    lines.append("\n1. TONG REWARD, MUC CAI THIEN & % AHU OFF")
    lines.append("-" * 116)
    lines.append(
        f"{'Scenario':28s} | {'V2 Reward':10s} | {'V3 Reward':10s} | {'Delta (+)':10s} | "
        f"{'Giam phat %':11s} | {'AHU OFF (V2->V3)':18s} | {'Runtime':8s}"
    )
    lines.append("-" * 116)
    sum_v2, sum_v3 = 0.0, 0.0
    for r3 in v3_results:
        sc = r3["scenario"]
        r2 = v2_map[sc]
        rw2, rw3 = r2["total_reward"], r3["total_reward"]
        sum_v2 += rw2
        sum_v3 += rw3
        delta = rw3 - rw2
        pct = 100.0 * delta / max(abs(rw2), 1e-9)
        off2 = _v2_ahu_off_pct(r2)
        off3 = r3["ahu_off_pct"]
        lines.append(
            f"{sc:28s} | {rw2:10.4f} | {rw3:10.4f} | {delta:+10.4f} | "
            f"{pct:+10.2f}% | {off2:5.1f}% -> {off3:5.1f}%   | {r3['elapsed_s']:6.1f}s"
        )
    lines.append("-" * 116)
    tot_delta = sum_v3 - sum_v2
    tot_pct = 100.0 * tot_delta / max(abs(sum_v2), 1e-9)
    lines.append(
        f"{'TONG 4 KICH BAN':28s} | {sum_v2:10.4f} | {sum_v3:10.4f} | {tot_delta:+10.4f} | "
        f"{tot_pct:+10.2f}% |"
    )

    lines.append("\n2. PHAN RA THANH PHAN LOSS (V2 -> V3, Reward Loss > 0, cang nho cang tot)")
    lines.append("-" * 116)
    lines.append(
        f"{'Scenario':28s} | {'Comfort (V2->V3)':18s} | {'ElecCost (V2->V3)':19s} | "
        f"{'GasCost (V2->V3)':19s} | {'Carbon (V2->V3)':21s}"
    )
    lines.append("-" * 116)
    for r3 in v3_results:
        r2 = v2_map[r3["scenario"]]
        c2, c3 = r2["components"], r3["components"]
        lines.append(
            f"{r3['scenario']:28s} | "
            f"{c2['prod_loss']:6.3f} -> {c3['prod_loss']:6.3f} | "
            f"{c2['elec_cost_loss']:6.3f} -> {c3['elec_cost_loss']:6.3f}   | "
            f"{c2['gas_cost_loss']:6.3f} -> {c3['gas_cost_loss']:6.3f}   | "
            f"{c2['carbon_total_loss']:7.3f} -> {c3['carbon_total_loss']:7.3f}"
        )

    lines.append("\n3. DIEN NANG / GAS kWh & DAU DA NHIET (V2 -> V3)")
    lines.append("-" * 116)
    for r3 in v3_results:
        r2 = v2_map[r3["scenario"]]
        k2, k3 = r2["kwh"], r3["kwh"]
        cr2 = r2.get("simultaneous_cr", {}).get("reward_loss", 0.0)
        cr3 = r3["simultaneous_cr"]["reward_loss"]
        lines.append(
            f"[{r3['scenario']:28s}] "
            f"Fan: {k2['fan']:6.0f}->{k3['fan']:6.0f} | "
            f"Chiller: {k2['chiller']:6.0f}->{k3['chiller']:6.0f} | "
            f"Gas: {k2['gas']:7.0f}->{k3['gas']:7.0f} kWh | "
            f"SimCR: {cr2:.2f}->{cr3:.2f} | "
            f"Work-AHU-OFF={r3['ahu_comfort_off_pct']:.1f}% | guarded={r3['guarded_steps']}"
        )

    lines.append("=" * 116)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--mode", choices=["v3_vs_cached_v2", "both", "v3_only"], default="v3_vs_cached_v2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-prefix", type=str, default="v3_evaluation_report")
    args = parser.parse_args()

    t0 = time.time()
    tasks: list[tuple[str, str, str, int]] = []
    if args.mode == "both":
        for tag in ("v2", "v3"):
            for b, w in TARGET_SCENARIOS:
                tasks.append((tag, b, w, args.steps))
    else:
        for b, w in TARGET_SCENARIOS:
            tasks.append(("v3", b, w, args.steps))

    print(
        f"Running {len(tasks)} evaluation tasks (steps={args.steps}, mode={args.mode}, workers={args.workers})...",
        flush=True,
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        all_res = list(pool.map(_run_one, tasks))

    if args.mode == "both":
        v2_results = [r for r in all_res if r["policy"] == "v2"]
        v3_results = [r for r in all_res if r["policy"] == "v3"]
        report = format_comparison(v3_results, v2_results)
        print("\n" + report, flush=True)
    elif args.mode == "v3_only":
        for r in all_res:
            c = r["components"]
            k = r["kwh"]
            print(
                f"[{r['scenario']:28s}] rw={r['total_reward']:9.4f} | "
                f"prod={c['prod_loss']:6.4f} elec={c['elec_cost_loss']:6.4f} gas={c['gas_cost_loss']:6.4f} carb={c['carbon_total_loss']:7.4f} | "
                f"AHU_OFF={r['ahu_off_pct']:5.1f}% (work {r['ahu_comfort_off_pct']:5.1f}%) | "
                f"Fan={k['fan']:.0f} Chill={k['chiller']:.0f} Gas={k['gas']:.0f} | SimCR={r['simultaneous_cr']['reward_loss']:.2f} | t={r['elapsed_s']:.1f}s",
                flush=True,
            )
        print(f"SUM V3 Reward = {sum(r['total_reward'] for r in all_res):.4f}", flush=True)
        return
    else:
        v3_results = all_res
        cached_path = PROJECT_ROOT / "v2_evaluation_report.json"
        if args.steps == 8640 and cached_path.exists():
            cached = json.loads(cached_path.read_text(encoding="utf-8"))
            v2_results = cached["v2"]
        else:
            raise RuntimeError("Cached V2 results only exist for 8640 steps; use --mode both for custom --steps.")
        report = format_comparison(v3_results, v2_results)
        print("\n" + report, flush=True)

    if args.steps == 8640:
        out_txt = PROJECT_ROOT / f"{args.out_prefix}.txt"
        out_json = PROJECT_ROOT / f"{args.out_prefix}.json"
        out_txt.write_text(report + "\n", encoding="utf-8")
        out_json.write_text(json.dumps({"v3": v3_results, "v2": v2_results}, indent=2), encoding="utf-8")
        print(f"\nSaved 8640-step report to {out_txt} (wall time: {time.time() - t0:.1f}s)", flush=True)
    else:
        print(f"\nFast benchmark finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
