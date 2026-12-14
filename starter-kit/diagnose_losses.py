#!/usr/bin/env python3
"""Loss Decomposition & Structural Waste Diagnosis for SupervisoryHybridPolicy.

Runs full 8640-step (30-day) real simulations in parallel across 4 representative
multi-climate / multi-scale scenarios without modifying my_policy.py, and writes
a comprehensive diagnostic report to `loss_diagnosis_report.txt`.
"""

from __future__ import annotations

import os

# Avoid BLAS/Numba thread oversubscription across parallel worker processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import concurrent.futures
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.my_policy import SupervisoryHybridPolicy  # noqa: E402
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


def _diagnose_one(args: tuple[str, str, int]) -> dict[str, Any]:
    building, weather, num_steps = args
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
    policy = SupervisoryHybridPolicy(meta, action_spec)

    obs, _ = env.reset()
    rf = env.reward_function
    sim = env.building.simulator
    hvac = sim._hvac
    ahus = hvac.air_handler._ahus
    vavs = hvac._vavs
    hws = hvac.hot_water_system
    dt = float(sim.time_step_sec)

    # Map AHU device_id -> list of VAVs served by that AHU
    ahu_vavs: dict[str, list[Any]] = {ahu.device_id(): [] for ahu in ahus}
    for vav in vavs.values():
        ahu_vavs[vav.air_handler.device_id()].append(vav)

    # 1. Component loss accumulators (in positive loss = -reward units)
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

    # Raw kWh accumulators
    kwh_fan = 0.0
    kwh_chiller = 0.0
    kwh_pump = 0.0
    kwh_gas = 0.0
    kwh_tank_loss = 0.0

    # 2. Time-window accumulators (4 mutually exclusive windows)
    win_loss = defaultdict(float)
    win_steps = defaultdict(int)
    win_prod = defaultdict(float)
    win_elec = defaultdict(float)
    win_gas = defaultdict(float)

    # 3. Structural waste metrics
    # (a) Simultaneous Cooling & Reheat on same AHU
    sim_cr_steps = 0
    sim_cr_ahu_steps = 0
    sim_cr_chiller_kwh = 0.0
    sim_cr_reheat_kwh = 0.0
    sim_cr_reward_loss = 0.0

    # (b) _sense() diagnostics
    day_stats: dict[str, dict[str, Any]] = {}
    potential_empty_zone_steps_after_leave = 0
    potential_empty_zone_steps_pm = 0
    total_occupied_hour_zone_steps = 0
    released_zone_steps_actual = 0

    # (c) HOT_WATER_BOOST diagnostics
    boost_activations = 0
    boost_steps = 0
    boost_gas_kwh = 0.0
    boost_gas_reward_loss = 0.0
    prev_boost_until = -1

    # (d) Night Flush potential (store per-step off-hours records & per-day chiller kWh)
    daily_chiller_kwh: dict[str, float] = defaultdict(float)
    daily_max_tout: dict[str, float] = defaultdict(lambda: -1e9)
    off_hour_records: list[tuple[str, float, float]] = []  # (next_day_str, tout, mass_mean)

    wp = float(rf._productivity_weight)
    we = float(rf._energy_cost_weight)
    wc = float(rf._carbon_emission_weight)
    w_sum = wp + we + wc

    # Pre-track zone arrival per day to know which zones became empty after occupancy
    zone_seen_occ_today: dict[str, set[str]] = defaultdict(set)

    for step_idx in range(num_steps):
        # Capture pre-step hour/day/targets status to classify pre-conditioning cleanly
        hour, day_idx = policy._clock(obs)
        now_comfort = (
            bool(obs[policy.now_col] > 0.5)
            if policy.now_col is not None
            else (policy.day_start <= hour < policy.day_end)
        )
        raw_action = policy.get_action(obs)
        action = validate_action(raw_action, action_spec)

        # Track HOT_WATER_BOOST trigger right after get_action()
        in_boost = (policy.k - 1) < policy.boost_until
        if policy.boost_until > prev_boost_until:
            boost_activations += 1
            prev_boost_until = policy.boost_until

        obs, reward, terminated, truncated, _ = env.step(action)
        r_val = float(reward)
        total_reward += r_val

        reward_info, reward_resp = env.get_reward_info_and_response()
        start_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.start_timestamp)
        end_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.end_timestamp)
        step_dt = (end_ts - start_ts).total_seconds()
        date_str = start_ts.strftime("%Y-%m-%d")

        # Extract exact power rates from reward_info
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
        tank_loss_w = float(hws.compute_thermal_dissipation_rate(
            hws.supply_water_temperature_sensor, ambient_temp
        ))
        kwh_tank_loss += tank_loss_w * step_dt / 3.6e6

        daily_chiller_kwh[date_str] += p_chiller * step_dt / 3.6e6
        if ambient_temp > daily_max_tout[date_str]:
            daily_max_tout[date_str] = ambient_temp

        # Exact reward decomposition matching SetpointEnergyCarbonRegretFunction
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

        frac_fan = (p_fan / p_elec) if p_elec > 1e-9 else 0.0
        frac_chiller = (p_chiller / p_elec) if p_elec > 1e-9 else 0.0
        frac_pump = (p_pump / p_elec) if p_elec > 1e-9 else 0.0

        step_fan_cost = step_elec_cost_loss * frac_fan
        step_chiller_cost = step_elec_cost_loss * frac_chiller
        step_pump_cost = step_elec_cost_loss * frac_pump

        loss_prod += step_prod_loss
        loss_elec_cost += step_elec_cost_loss
        loss_fan_cost += step_fan_cost
        loss_chiller_cost += step_chiller_cost
        loss_pump_cost += step_pump_cost
        loss_gas_cost += step_gas_cost_loss
        loss_carbon_elec += step_carbon_elec_loss
        loss_carbon_gas += step_carbon_gas_loss
        loss_carbon_total += step_carbon_elec_loss + step_carbon_gas_loss

        loss_fan_total += (step_elec_cost_loss + step_carbon_elec_loss) * frac_fan
        loss_chiller_total += (step_elec_cost_loss + step_carbon_elec_loss) * frac_chiller
        loss_pump_total += (step_elec_cost_loss + step_carbon_elec_loss) * frac_pump
        loss_gas_total += step_gas_cost_loss + step_carbon_gas_loss

        # 2. Time-window classification (4 mutually exclusive buckets)
        tot_occ = float(reward_resp.total_occupancy)
        if now_comfort:
            if policy.leaving or tot_occ <= 0.0:
                wkey = "3_work_leaving_or_empty"
            else:
                wkey = "2_work_occupied"
        else:
            # Check if any AHU or boiler is running during morning pre-conditioning window
            wait = policy._hours_to_start(hour, day_idx)
            if wait <= policy.LEAD_MAX_HOURS:
                wkey = "1_morning_precond"
            else:
                wkey = "4_off_hours_weekend"

        step_loss = -r_val
        win_loss[wkey] += step_loss
        win_steps[wkey] += 1
        win_prod[wkey] += step_prod_loss
        win_elec[wkey] += step_elec_cost_loss + step_carbon_elec_loss
        win_gas[wkey] += step_gas_cost_loss + step_carbon_gas_loss

        # 3a. Simultaneous Cooling & Reheat per AHU (only compute when both chiller & gas are active!)
        if p_chiller > 10.0 and p_gas > 10.0:
            recirc_temps = sim._recirculation_temps(sim.building.get_zone_average_temps())
            step_had_cr = False
            elec_loss_per_w = ((step_elec_cost_loss + step_carbon_elec_loss) / p_elec) if p_elec > 1e-9 else 0.0
            gas_loss_per_w = ((step_gas_cost_loss + step_carbon_gas_loss) / p_gas) if p_gas > 1e-9 else 0.0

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
                    sim_cr_ahu_steps += 1
                    sim_cr_chiller_kwh += cool_elec_w * step_dt / 3.6e6
                    sim_cr_reheat_kwh += reheat_w_ahu * step_dt / 3.6e6
                    sim_cr_reward_loss += cool_elec_w * elec_loss_per_w + reheat_w_ahu * gas_loss_per_w
            if step_had_cr:
                sim_cr_steps += 1

        # 3b. _sense() tracking on workdays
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
            if policy.day_off:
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

        # 3c. HOT_WATER_BOOST accounting
        if in_boost:
            boost_steps += 1
            boost_gas_kwh += p_gas * step_dt / 3.6e6
            boost_gas_reward_loss += step_gas_cost_loss + step_carbon_gas_loss

        # 3d. Night Flush potential record (off-hours)
        if not now_comfort and policy.mass is not None:
            # Associate evening (>=19:00) with next calendar day, pre-dawn (<06:00) with same calendar day
            if start_ts.hour >= int(policy.day_end):
                target_day = (start_ts + np.timedelta64(1, "D")).strftime("%Y-%m-%d")
            else:
                target_day = date_str
            off_hour_records.append((target_day, ambient_temp, float(np.mean(policy.mass))))

        if (step_idx + 1) % 2160 == 0:
            print(
                f"  [{building}/{weather}] {step_idx + 1}/{num_steps} steps "
                f"(reward={total_reward:.2f}, elapsed={time.time() - t0:.0f}s)",
                flush=True,
            )

        if terminated or truncated:
            break

    released_zone_steps_actual = int(policy.stats.get("released_zone_steps", 0))

    # Summarize _sense() across workdays with occupancy
    workdays = [d for d in day_stats.values() if d["had_occ"]]
    n_workdays = len(workdays)
    n_day_off = sum(1 for d in workdays if d["day_off_triggered"])
    n_low_samples = sum(1 for d in workdays if d["max_samples"] < policy.OCC_MIN_SAMPLES)
    n_released_days = sum(1 for d in workdays if d["had_release"])

    # Summarize Night Flush potential on nights before high-cooling days
    high_cool_days = {
        d for d, ckwh in daily_chiller_kwh.items()
        if ckwh >= 15.0 or daily_max_tout[d] >= 297.0
    }
    nf_steps_all_off = 0
    nf_steps_before_hot = 0
    nf_deltas_hot = []
    for target_day, tout, mass_mean in off_hour_records:
        if tout < mass_mean - 2.0:
            nf_steps_all_off += 1
            if target_day in high_cool_days:
                nf_steps_before_hot += 1
                nf_deltas_hot.append(mass_mean - tout)

    elapsed = time.time() - t0
    return {
        "scenario": f"{building}/{weather}",
        "nz": policy.nz,
        "na": policy.na,
        "elapsed_s": elapsed,
        "total_reward": total_reward,
        "total_loss": -total_reward,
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
            "workdays": n_workdays,
            "day_off_days": n_day_off,
            "low_sample_days": n_low_samples,
            "released_days": n_released_days,
            "final_samples": len(policy.samples),
            "departures_seen": int(policy.stats.get("departures_seen", 0)),
            "departures_credited": int(policy.stats.get("departures_credited", 0)),
            "released_zone_steps_actual": released_zone_steps_actual,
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
        "night_flush": {
            "high_cool_days": len(high_cool_days),
            "steps_all_off": nf_steps_all_off,
            "steps_before_hot_day": nf_steps_before_hot,
            "mean_delta_k_hot": float(np.mean(nf_deltas_hot)) if nf_deltas_hot else 0.0,
        },
    }


def format_report(results: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("=" * 96)
    lines.append("LOSS DECOMPOSITION & STRUCTURAL WASTE DIAGNOSIS REPORT (SupervisoryHybridPolicy, 8640 steps)")
    lines.append("=" * 96)

    # Table 1: Component decomposition
    lines.append("\n1. PHAN RA DIEM PHAT THEO THANH PHAN (Reward Loss > 0 & % Tong Diem Mat)")
    lines.append("-" * 96)
    hdr1 = (
        f"{'Scenario':28s} | {'Total':7s} | {'Comfort':12s} | "
        f"{'ElecCost':12s} | {'GasCost':11s} | {'Carbon':12s}"
    )
    lines.append(hdr1)
    lines.append("-" * 96)
    for r in results:
        L = max(r["total_loss"], 1e-9)
        c = r["components"]
        lines.append(
            f"{r['scenario']:28s} | {L:7.3f} | "
            f"{c['prod_loss']:5.2f} ({100*c['prod_loss']/L:4.1f}%) | "
            f"{c['elec_cost_loss']:5.2f} ({100*c['elec_cost_loss']/L:4.1f}%) | "
            f"{c['gas_cost_loss']:4.2f} ({100*c['gas_cost_loss']/L:4.1f}%) | "
            f"{c['carbon_total_loss']:5.2f} ({100*c['carbon_total_loss']/L:4.1f}%)"
        )

    lines.append("\n   Chi tiet Thiet bi (Cost + Carbon quy doi sang Reward Loss & kWh):")
    lines.append("-" * 96)
    lines.append(
        f"{'Scenario':28s} | {'Fan (L / kWh)':19s} | {'Chiller (L / kWh)':21s} | "
        f"{'Pump (L / kWh)':16s} | {'Boiler Gas (L / kWh)':22s}"
    )
    lines.append("-" * 96)
    for r in results:
        c = r["components"]
        k = r["kwh"]
        lines.append(
            f"{r['scenario']:28s} | "
            f"{c['fan_total_loss']:5.2f} / {k['fan']:7.0f} | "
            f"{c['chiller_total_loss']:6.2f} / {k['chiller']:8.0f} | "
            f"{c['pump_total_loss']:4.2f} / {k['pump']:6.0f} | "
            f"{c['gas_total_loss']:6.2f} / {k['gas']:9.0f}"
        )

    # Table 2: Time window decomposition
    lines.append("\n2. PHAN RA DIEM MAT THEO 4 KHUNG THOI GIAN (Reward Loss & % Tong Diem Mat)")
    lines.append("-" * 96)
    lines.append(
        f"{'Scenario':28s} | {'1.Pre-cond':14s} | {'2.Work(Occ)':14s} | "
        f"{'3.Leaving/Emp':14s} | {'4.Off/Wknd':14s}"
    )
    lines.append("-" * 96)
    for r in results:
        L = max(r["total_loss"], 1e-9)
        w = r["windows"]
        lines.append(
            f"{r['scenario']:28s} | "
            f"{w['1_morning_precond']['loss']:5.2f} ({100*w['1_morning_precond']['loss']/L:4.1f}%) | "
            f"{w['2_work_occupied']['loss']:5.2f} ({100*w['2_work_occupied']['loss']/L:4.1f}%) | "
            f"{w['3_work_leaving_or_empty']['loss']:5.2f} ({100*w['3_work_leaving_or_empty']['loss']/L:4.1f}%) | "
            f"{w['4_off_hours_weekend']['loss']:5.2f} ({100*w['4_off_hours_weekend']['loss']/L:4.1f}%)"
        )

    # Table 3: 4 structural wastes
    lines.append("\n3. DO 4 LANG PHI CAU TRUC CUA LOI VAT LY")
    lines.append("-" * 96)
    for r in results:
        L = max(r["total_loss"], 1e-9)
        cr = r["simultaneous_cr"]
        sn = r["sense"]
        hb = r["hot_water_boost"]
        nf = r["night_flush"]
        day_off_pct = 100.0 * sn["day_off_days"] / max(sn["workdays"], 1)
        low_s_pct = 100.0 * sn["low_sample_days"] / max(sn["workdays"], 1)
        rel_cov = 100.0 * sn["released_zone_steps_actual"] / max(sn["potential_empty_after_leave"], 1)
        lines.append(f"\n[{r['scenario']}] ({r['nz']} zones, {r['na']} AHUs, total_reward={r['total_reward']:.4f}, runtime={r['elapsed_s']:.1f}s)")
        lines.append(
            f"  (a) Dau da nhiet (Simultaneous Cool+Reheat): {cr['steps']} steps ({cr['ahu_steps']} AHU-steps), "
            f"Chiller={cr['chiller_kwh']:.1f} kWh, Reheat={cr['reheat_kwh']:.1f} kWh, "
            f"RewardLoss={cr['reward_loss']:.3f} ({100*cr['reward_loss']/L:.1f}%)"
        )
        lines.append(
            f"  (b) _sense() vo hieu hoa: day_off={sn['day_off_days']}/{sn['workdays']} ngay ({day_off_pct:.1f}%), "
            f"chua du 8 mau={sn['low_sample_days']}/{sn['workdays']} ngay ({low_s_pct:.1f}%), "
            f"samples_cuoi={sn['final_samples']}, credited={sn['departures_credited']}/{sn['departures_seen']}"
        )
        lines.append(
            f"      Tha troi phong trong: thuc te={sn['released_zone_steps_actual']} vs "
            f"tiem nang sau roi phong={sn['potential_empty_after_leave']} ({rel_cov:.1f}%), "
            f"tiem nang buoi chieu >=13h={sn['potential_empty_pm']}"
        )
        lines.append(
            f"  (c) HOT_WATER_BOOST (350 K): {hb['activations']} lan kich hoat, {hb['steps']} buoc, "
            f"Gas={hb['gas_kwh']:.1f} kWh ({hb['gas_pct']:.1f}% tong gas), "
            f"RewardLoss={hb['reward_loss']:.3f} ({100*hb['reward_loss']/L:.1f}%), "
            f"Tank standing loss={r['kwh']['tank_loss']:.1f} kWh"
        )
        lines.append(
            f"  (d) Tiem nang Night Flush (T_out < T_mass - 2K): {nf['steps_before_hot_day']} buoc "
            f"truoc {nf['high_cool_days']} ngay lam mat cao (delta_T TB={nf['mean_delta_k_hot']:.2f} K); "
            f"tong off-hours thoa dieu kien={nf['steps_all_off']} buoc"
        )

    lines.append("\n" + "=" * 96)
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    tasks = [(b, w, 8640) for b, w in TARGET_SCENARIOS]
    print(f"Running parallel 8640-step diagnosis on {len(tasks)} scenarios...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(tasks)) as pool:
        results = list(pool.map(_diagnose_one, tasks))

    report = format_report(results)
    print("\n" + report, flush=True)
    out_txt = PROJECT_ROOT / "loss_diagnosis_report.txt"
    out_json = PROJECT_ROOT / "loss_diagnosis_report.json"
    out_txt.write_text(report + "\n", encoding="utf-8")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved report to: {out_txt} (total elapsed: {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
