#!/usr/bin/env python3
"""Parallel Evaluator & Loss Decomposition Comparator for BreakthroughPhysicsPolicy (V2).

Evaluates `BreakthroughPhysicsPolicy` (`my_policy_v2.py`) — and optionally
`SupervisoryHybridPolicy` (`my_policy.py`) for same-horizon smoke tests —
on the 4 multi-climate benchmark scenarios without modifying `my_policy.py`.
"""

from __future__ import annotations

import os

# Prevent BLAS/Numba thread contention across parallel processes on Windows.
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

from smart_buildings.my_policy import SupervisoryHybridPolicy  # noqa: E402
from my_policy_v2 import BreakthroughPhysicsPolicy  # noqa: E402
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
    if policy_tag == "v2":
        policy = BreakthroughPhysicsPolicy(meta, action_spec)
    elif policy_tag == "v1":
        policy = SupervisoryHybridPolicy(meta, action_spec)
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
    loss_fan_cost = 0.0
    loss_chiller_cost = 0.0
    loss_pump_cost = 0.0
    loss_gas_cost = 0.0
    loss_carbon_total = 0.0
    loss_carbon_elec = 0.0
    loss_carbon_gas = 0.0
    loss_fan_total = 0.0
    loss_chiller_total = 0.0
    loss_pump_total = 0.0
    loss_gas_total = 0.0

    kwh_fan = 0.0
    kwh_chiller = 0.0
    kwh_pump = 0.0
    kwh_gas = 0.0
    kwh_tank_loss = 0.0

    win_loss = defaultdict(float)
    win_steps = defaultdict(int)
    win_prod = defaultdict(float)
    win_elec = defaultdict(float)
    win_gas = defaultdict(float)

    sim_cr_steps = 0
    sim_cr_ahu_steps = 0
    sim_cr_chiller_kwh = 0.0
    sim_cr_reheat_kwh = 0.0
    sim_cr_reward_loss = 0.0

    day_stats: dict[str, dict[str, Any]] = {}
    potential_empty_zone_steps_after_leave = 0
    potential_empty_zone_steps_pm = 0
    total_occupied_hour_zone_steps = 0

    boost_activations = 0
    boost_steps = 0
    boost_gas_kwh = 0.0
    boost_gas_reward_loss = 0.0
    prev_boost_until = -1

    wp = float(rf._productivity_weight)
    we = float(rf._energy_cost_weight)
    wc = float(rf._carbon_emission_weight)
    w_sum = wp + we + wc

    zone_seen_occ_today: dict[str, set[str]] = defaultdict(set)
    max_step_prod_loss = 0.0

    for step_idx in range(num_steps):
        hour, day_idx = policy._clock(obs)
        now_comfort = (
            bool(obs[policy.now_col] > 0.5)
            if policy.now_col is not None
            else (policy.day_start <= hour < policy.day_end)
        )
        raw_action = policy.get_action(obs)
        action = validate_action(raw_action, action_spec)

        boost_until = int(getattr(policy, "boost_until", -1))
        in_boost = (policy.k - 1) < boost_until
        if boost_until > prev_boost_until:
            boost_activations += 1
            prev_boost_until = boost_until
        elif getattr(policy, "water_target", 310.0) >= 349.5:
            in_boost = True

        obs, reward, terminated, truncated, _ = env.step(action)
        r_val = float(reward)
        total_reward += r_val

        reward_info, reward_resp = env.get_reward_info_and_response()
        start_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.start_timestamp)
        end_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.end_timestamp)
        step_dt = (end_ts - start_ts).total_seconds()
        date_str = start_ts.strftime("%Y-%m-%d")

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

        ambient_temp = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
        tank_loss_w = float(
            hws.compute_thermal_dissipation_rate(hws.supply_water_temperature_sensor, ambient_temp)
        )
        kwh_tank_loss += tank_loss_w * step_dt / 3.6e6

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
        if step_prod_loss > max_step_prod_loss:
            max_step_prod_loss = step_prod_loss
        step_elec_cost_loss = (c_elec / c_max if c_max > 0 else 0.0) * we / w_sum
        step_gas_cost_loss = (c_gas / c_max if c_max > 0 else 0.0) * we / w_sum
        step_carbon_elec_loss = (g_elec / g_max if g_max > 0 else 0.0) * wc / w_sum
        step_carbon_gas_loss = (g_gas / g_max if g_max > 0 else 0.0) * wc / w_sum

        frac_fan = (p_fan / p_elec) if p_elec > 1e-9 else 0.0
        frac_chiller = (p_chiller / p_elec) if p_elec > 1e-9 else 0.0
        frac_pump = (p_pump / p_elec) if p_elec > 1e-9 else 0.0

        loss_prod += step_prod_loss
        loss_elec_cost += step_elec_cost_loss
        loss_fan_cost += step_elec_cost_loss * frac_fan
        loss_chiller_cost += step_elec_cost_loss * frac_chiller
        loss_pump_cost += step_elec_cost_loss * frac_pump
        loss_gas_cost += step_gas_cost_loss
        loss_carbon_elec += step_carbon_elec_loss
        loss_carbon_gas += step_carbon_gas_loss
        loss_carbon_total += step_carbon_elec_loss + step_carbon_gas_loss

        loss_fan_total += (step_elec_cost_loss + step_carbon_elec_loss) * frac_fan
        loss_chiller_total += (step_elec_cost_loss + step_carbon_elec_loss) * frac_chiller
        loss_pump_total += (step_elec_cost_loss + step_carbon_elec_loss) * frac_pump
        loss_gas_total += step_gas_cost_loss + step_carbon_gas_loss

        # Fixed 3.0h pre-dawn window for apples-to-apples window comparison with V1 report
        tot_occ = float(reward_resp.total_occupancy)
        if now_comfort:
            if policy.leaving or tot_occ <= 0.0:
                wkey = "3_work_leaving_or_empty"
            else:
                wkey = "2_work_occupied"
        else:
            wait = policy._hours_to_start(hour, day_idx)
            if wait <= 3.0:
                wkey = "1_morning_precond"
            else:
                wkey = "4_off_hours_weekend"

        step_loss = -r_val
        win_loss[wkey] += step_loss
        win_steps[wkey] += 1
        win_prod[wkey] += step_prod_loss
        win_elec[wkey] += step_elec_cost_loss + step_carbon_elec_loss
        win_gas[wkey] += step_gas_cost_loss + step_carbon_gas_loss

        if p_chiller > 10.0 and p_gas > 10.0:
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
                cool_elec_w = abs(
                    float(ahu.compute_cooling_electrical_energy_rate(r_temp, ambient_temp))
                )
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
                            c_water = (
                                constants.WATER_HEAT_CAPACITY * constants.WATER_DENSITY * q_w
                            )
                            q_air = (
                                float(vav.flow_rate_demand) * 1.2 * constants.AIR_HEAT_CAPACITY
                            )
                            max_air_heat = q_air * max(308.15 - supply_t, 0.0)
                            reheat_w_ahu += min(
                                c_water * max(water_t - supply_t, 0.0), max_air_heat
                            )
                if reheat_w_ahu > 10.0:
                    step_had_cr = True
                    sim_cr_ahu_steps += 1
                    sim_cr_chiller_kwh += cool_elec_w * step_dt / 3.6e6
                    sim_cr_reheat_kwh += reheat_w_ahu * step_dt / 3.6e6
                    sim_cr_reward_loss += (
                        cool_elec_w * elec_loss_per_w + reheat_w_ahu * gas_loss_per_w
                    )
            if step_had_cr:
                sim_cr_steps += 1

        if now_comfort:
            dinfo = day_stats.setdefault(
                date_str,
                {
                    "had_occ": False,
                    "day_off_triggered": False,
                    "max_samples": 0,
                    "had_release": False,
                },
            )
            if tot_occ > 0:
                dinfo["had_occ"] = True
            if bool(getattr(policy, "day_off", False)):
                dinfo["day_off_triggered"] = True
            dinfo["max_samples"] = max(dinfo["max_samples"], len(policy.samples))
            if policy.released.any():
                dinfo["had_release"] = True

            for zid, zinfo in reward_info.zone_reward_infos.items():
                total_occupied_hour_zone_steps += 1
                z_occ = float(zinfo.average_occupancy)
                if z_occ > 0.0:
                    zone_seen_occ_today[date_str].add(zid)
                else:
                    if zid in zone_seen_occ_today[date_str]:
                        potential_empty_zone_steps_after_leave += 1
                    if hour >= 13.0:
                        potential_empty_zone_steps_pm += 1

        if in_boost:
            boost_steps += 1
            boost_gas_kwh += p_gas * step_dt / 3.6e6
            boost_gas_reward_loss += step_gas_cost_loss + step_carbon_gas_loss

        if num_steps >= 2160 and (step_idx + 1) % 2160 == 0:
            print(
                f"  [{policy_tag}:{building}/{weather}] {step_idx + 1}/{num_steps} steps "
                f"(reward={total_reward:.3f}, prod_loss={loss_prod:.3f}, elapsed={time.time() - t0:.0f}s)",
                flush=True,
            )

        if terminated or truncated:
            break

    workdays = [d for d in day_stats.values() if d["had_occ"]]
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
        "max_step_prod_loss": max_step_prod_loss,
        "guarded_steps": int(policy.stats.get("guarded_steps", 0)),
        "policy_diag": policy.experiment_diagnostics() if hasattr(policy, "experiment_diagnostics") else {},
        "components": {
            "prod_loss": loss_prod,
            "elec_cost_loss": loss_elec_cost,
            "fan_cost_loss": loss_fan_cost,
            "chiller_cost_loss": loss_chiller_cost,
            "pump_cost_loss": loss_pump_cost,
            "gas_cost_loss": loss_gas_cost,
            "carbon_total_loss": loss_carbon_total,
            "carbon_elec_loss": loss_carbon_elec,
            "carbon_gas_loss": loss_carbon_gas,
            "fan_total_loss": loss_fan_total,
            "chiller_total_loss": loss_chiller_total,
            "pump_total_loss": loss_pump_total,
            "gas_total_loss": loss_gas_total,
        },
        "kwh": {
            "fan": kwh_fan,
            "chiller": kwh_chiller,
            "pump": kwh_pump,
            "gas": kwh_gas,
            "tank_loss": kwh_tank_loss,
        },
        "windows": {
            k: {
                "steps": win_steps[k],
                "loss": win_loss[k],
                "prod": win_prod[k],
                "elec": win_elec[k],
                "gas": win_gas[k],
            }
            for k in (
                "1_morning_precond",
                "2_work_occupied",
                "3_work_leaving_or_empty",
                "4_off_hours_weekend",
            )
        },
        "simultaneous_cr": {
            "steps": sim_cr_steps,
            "ahu_steps": sim_cr_ahu_steps,
            "chiller_kwh": sim_cr_chiller_kwh,
            "reheat_kwh": sim_cr_reheat_kwh,
            "reward_loss": sim_cr_reward_loss,
        },
        "sense": {
            "workdays": len(workdays),
            "released_days": sum(1 for d in workdays if d["had_release"]),
            "final_samples": len(policy.samples),
            "arrivals_seen": int(policy.stats.get("arrivals_seen", 0)),
            "arrivals_credited": int(policy.stats.get("arrivals_credited", 0)),
            "departures_seen": int(policy.stats.get("departures_seen", 0)),
            "departures_credited": int(policy.stats.get("departures_credited", 0)),
            "released_zone_steps_actual": int(policy.stats.get("released_zone_steps", 0)),
            "potential_empty_after_leave": potential_empty_zone_steps_after_leave,
            "potential_empty_pm": potential_empty_zone_steps_pm,
            "total_work_zone_steps": total_occupied_hour_zone_steps,
        },
        "hot_water_boost": {
            "activations": boost_activations,
            "steps": boost_steps,
            "gas_kwh": boost_gas_kwh,
            "gas_pct": (100.0 * boost_gas_kwh / kwh_gas) if kwh_gas > 1e-9 else 0.0,
            "reward_loss": boost_gas_reward_loss,
        },
        "night_flush_ahu_steps": int(policy.stats.get("night_flush_ahu_steps", 0)),
    }


def format_comparison(v2_results: list[dict[str, Any]], v1_results: list[dict[str, Any]]) -> str:
    v1_map = {r["scenario"]: r for r in v1_results}
    lines: list[str] = []
    steps = v2_results[0]["steps"] if v2_results else 0
    lines.append("=" * 108)
    lines.append(f"BREAKTHROUGH PHYSICS V2 vs SUPERVISORY HYBRID V1 COMPARISON ({steps} steps)")
    lines.append("=" * 108)

    # Table 1: Overall Reward & Runtime
    lines.append("\n1. TONG REWARD, MUC CAI THIEN & THOI GIAN CHAY")
    lines.append("-" * 108)
    lines.append(
        f"{'Scenario':28s} | {'V1 Reward':10s} | {'V2 Reward':10s} | {'Delta (+)':10s} | "
        f"{'Giam phat %':11s} | {'Guarded':7s} | {'Runtime V2':10s}"
    )
    lines.append("-" * 108)
    sum_v1 = 0.0
    sum_v2 = 0.0
    for r2 in v2_results:
        sc = r2["scenario"]
        r1 = v1_map[sc]
        rw1 = r1["total_reward"]
        rw2 = r2["total_reward"]
        sum_v1 += rw1
        sum_v2 += rw2
        delta = rw2 - rw1
        pct = 100.0 * delta / max(abs(rw1), 1e-9)
        lines.append(
            f"{sc:28s} | {rw1:10.4f} | {rw2:10.4f} | {delta:+10.4f} | "
            f"{pct:+10.2f}% | {r2['guarded_steps']:7d} | {r2['elapsed_s']:8.1f}s"
        )
    lines.append("-" * 108)
    tot_delta = sum_v2 - sum_v1
    tot_pct = 100.0 * tot_delta / max(abs(sum_v1), 1e-9)
    lines.append(
        f"{'TONG 4 KICH BAN':28s} | {sum_v1:10.4f} | {sum_v2:10.4f} | {tot_delta:+10.4f} | "
        f"{tot_pct:+10.2f}% | {'':7s} |"
    )

    # Table 2: Component Breakdown V1 vs V2
    lines.append("\n2. PHAN RA THANH PHAN LOSS (V1 -> V2, don vi Reward Loss > 0, cang nho cang tot)")
    lines.append("-" * 108)
    lines.append(
        f"{'Scenario':28s} | {'Comfort (V1->V2)':18s} | {'ElecCost (V1->V2)':19s} | "
        f"{'GasCost (V1->V2)':19s} | {'Carbon (V1->V2)':21s}"
    )
    lines.append("-" * 108)
    for r2 in v2_results:
        r1 = v1_map[r2["scenario"]]
        c1, c2 = r1["components"], r2["components"]
        lines.append(
            f"{r2['scenario']:28s} | "
            f"{c1['prod_loss']:6.3f} -> {c2['prod_loss']:6.3f} | "
            f"{c1['elec_cost_loss']:6.3f} -> {c2['elec_cost_loss']:6.3f}   | "
            f"{c1['gas_cost_loss']:6.3f} -> {c2['gas_cost_loss']:6.3f}   | "
            f"{c1['carbon_total_loss']:7.3f} -> {c2['carbon_total_loss']:7.3f}"
        )

    # Table 3: Window Breakdown V1 vs V2
    lines.append("\n3. PHAN RA THEO 4 KHUNG THOI GIAN (V1 -> V2 Reward Loss)")
    lines.append("-" * 108)
    lines.append(
        f"{'Scenario':28s} | {'1.Pre-cond':18s} | {'2.Work(Occ)':19s} | "
        f"{'3.Leaving/Emp':19s} | {'4.Off/Wknd':18s}"
    )
    lines.append("-" * 108)
    for r2 in v2_results:
        r1 = v1_map[r2["scenario"]]
        w1, w2 = r1["windows"], r2["windows"]
        lines.append(
            f"{r2['scenario']:28s} | "
            f"{w1['1_morning_precond']['loss']:6.2f} -> {w2['1_morning_precond']['loss']:6.2f} | "
            f"{w1['2_work_occupied']['loss']:6.2f} -> {w2['2_work_occupied']['loss']:6.2f}  | "
            f"{w1['3_work_leaving_or_empty']['loss']:6.2f} -> {w2['3_work_leaving_or_empty']['loss']:6.2f}  | "
            f"{w1['4_off_hours_weekend']['loss']:6.3f} -> {w2['4_off_hours_weekend']['loss']:6.3f}"
        )

    # Table 4: Structural Waste Metrics V1 vs V2
    lines.append("\n4. CAI THIEN 4 LANG PHI CAU TRUC (V1 -> V2)")
    lines.append("-" * 108)
    for r2 in v2_results:
        r1 = v1_map[r2["scenario"]]
        s1, s2 = r1["sense"], r2["sense"]
        b1, b2 = r1["hot_water_boost"], r2["hot_water_boost"]
        cr1, cr2 = r1["simultaneous_cr"], r2["simultaneous_cr"]
        cov1 = 100.0 * s1["released_zone_steps_actual"] / max(s1["potential_empty_after_leave"], 1)
        cov2 = 100.0 * s2["released_zone_steps_actual"] / max(s2["potential_empty_after_leave"], 1)
        diag = r2.get("policy_diag", {})
        lines.append(
            f"[{r2['scenario']}] "
            f"Released: {s1['released_zone_steps_actual']} ({cov1:.1f}%) -> {s2['released_zone_steps_actual']} ({cov2:.1f}%) "
            f"[arr_cred={s2.get('arrivals_credited', 0)}/{s2.get('arrivals_seen', 0)}, "
            f"dep_cred={s2['departures_credited']}/{s2['departures_seen']}] | "
            f"350K Boost Loss: {b1['reward_loss']:.2f} -> {b2['reward_loss']:.2f} | "
            f"TankLoss: {r1['kwh']['tank_loss']:.0f} -> {r2['kwh']['tank_loss']:.0f} kWh | "
            f"SimCR Loss: {cr1['reward_loss']:.2f} -> {cr2['reward_loss']:.2f} | "
            f"NightFlush AHU-steps: {r2.get('night_flush_ahu_steps', 0)} | "
            f"lead_scale={diag.get('lead_scale', 1.0):.2f}, arr_hr={diag.get('expected_arrival_hour', 6.0):.2f}"
        )

    lines.append("=" * 108)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--mode", choices=["v2_vs_cached_v1", "both", "v2_only"], default="v2_vs_cached_v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-prefix", type=str, default="v2_evaluation_report")
    args = parser.parse_args()

    t0 = time.time()
    tasks: list[tuple[str, str, str, int]] = []
    if args.mode == "both":
        for tag in ("v1", "v2"):
            for b, w in TARGET_SCENARIOS:
                tasks.append((tag, b, w, args.steps))
    else:
        for b, w in TARGET_SCENARIOS:
            tasks.append(("v2", b, w, args.steps))

    print(
        f"Running {len(tasks)} evaluation tasks (steps={args.steps}, mode={args.mode}, workers={args.workers})...",
        flush=True,
    )
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        all_res = list(pool.map(_run_one, tasks))

    if args.mode == "both":
        v1_results = [r for r in all_res if r["policy"] == "v1"]
        v2_results = [r for r in all_res if r["policy"] == "v2"]
        report = format_comparison(v2_results, v1_results)
        print("\n" + report, flush=True)
    elif args.mode == "v2_only":
        v2_results = all_res
        for r in v2_results:
            c = r["components"]
            w = r["windows"]
            s = r["sense"]
            diag = r.get("policy_diag", {})
            print(
                f"[{r['scenario']:28s}] rw={r['total_reward']:9.4f} | "
                f"prod={c['prod_loss']:6.4f} elec={c['elec_cost_loss']:6.4f} gas={c['gas_cost_loss']:6.4f} carb={c['carbon_total_loss']:7.4f} | "
                f"pre={w['1_morning_precond']['loss']:5.2f} occ={w['2_work_occupied']['loss']:5.2f} lv={w['3_work_leaving_or_empty']['loss']:5.2f} off={w['4_off_hours_weekend']['loss']:5.3f} | "
                f"rel={s['released_zone_steps_actual']} ({s['departures_credited']}/{s['departures_seen']}) lead={diag.get('lead_scale',1.0):.2f} t={r['elapsed_s']:.1f}s",
                flush=True,
            )
        print(f"SUM V2 Reward = {sum(r['total_reward'] for r in v2_results):.4f} (vs V1 1152-step = -24.7208)", flush=True)
        return
    else:
        v2_results = all_res
        cached_path = PROJECT_ROOT / "loss_diagnosis_report.json"
        if args.steps == 8640 and cached_path.exists():
            v1_results = json.loads(cached_path.read_text(encoding="utf-8"))
        else:
            raise RuntimeError("Cached V1 results only exist for 8640 steps; use --mode both for custom --steps.")
        report = format_comparison(v2_results, v1_results)
        print("\n" + report, flush=True)

    if args.steps == 8640:
        out_txt = PROJECT_ROOT / f"{args.out_prefix}.txt"
        out_json = PROJECT_ROOT / f"{args.out_prefix}.json"
        out_txt.write_text(report + "\n", encoding="utf-8")
        out_json.write_text(json.dumps({"v2": v2_results, "v1": v1_results}, indent=2), encoding="utf-8")
        print(f"\nSaved 8640-step report to {out_txt} (wall time: {time.time() - t0:.1f}s)", flush=True)
    else:
        print(f"\nSmoke test finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
