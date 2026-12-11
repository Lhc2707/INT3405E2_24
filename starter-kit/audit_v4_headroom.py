#!/usr/bin/env python3
"""Breakthrough & Generalization Headroom Audit for V4 Design (`audit_v4_headroom.py`).

Runs `RefinedBreakthroughPolicy` (`my_policy_v2_5.py`, unmodified) in parallel
across an 8-scenario stratified benchmark spanning all 6 buildings, all 5 climate
stations (including `45.6 C` summer Phoenix, `-42 C` January Fairbanks, 24/7
tropical Singapore, and leaky `U=2.08` `building_train_7`), and quantifies exact
reward-loss headroom (in `%` and Kaggle `/step` units) across the 4 V4 levers:
  (A) Smart AHU Gating (avoiding AHU fixed fan + 30% OA tax on tiny `<0.3 K` / 1-3 zone drifts)
  (B) Multi-Hour Thermal Storage / MPC (shifting peak `12:00-19:00` Elec+Carbon & COP arbitrage)
  (C) Online 30-Day Schedule & Empty-Zone / Empty-AHU Learning (ground-truth `O_z == 0` waste)
  (D) Boundary Transitions & Hot-Water Tank / Shared-Pump Dynamics (residual after V2.5)
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "2")

import argparse
import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v2_5 import RefinedBreakthroughPolicy  # noqa: E402
from smart_buildings.evaluate import (  # noqa: E402
    DEFAULT_SCENARIOS_DIR,
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.simulator import smart_device  # noqa: E402
from smart_buildings.smart_control.utils import constants, conversion_utils  # noqa: E402

# 8-scenario stratified benchmark covering all 6 buildings & all 5 climates
EXTENDED_8_SCENARIOS = [
    # Original 4 local scenarios
    ("building_train_1", "atlanta_2"),     # 39z, 4 AHU, U=1.30, occ=2 (Temperate Spring)
    ("building_train_2", "denver_8"),      # 85z, 9 AHU, U=1.68, occ=2 (Large Cold-Swing Nov)
    ("building_train_8", "fairbanks_8"),   # 30z, 3 AHU, U=1.50, occ=2 (Subarctic Oct/Nov)
    ("building_train_4", "phoenix_8"),     # 54z, 6 AHU, U=1.18, occ=1 (Desert Autumn)
    # 4 heavy / unrepresented regimes matching Kaggle test distribution
    ("building_train_8", "phoenix_4"),     # 30z, 3 AHU, U=1.50, occ=2 (Rank #1: 45.6C Summer Desert!)
    ("building_train_1", "fairbanks_1"),   # 39z, 4 AHU, U=1.30, occ=2 (Rank #2: -42.0C Jan Deep Freeze!)
    ("building_train_5", "singapore_4"),   # 79z, 8 AHU, U=1.59, occ=2 (Large Tropical 24/7 Cooling!)
    ("building_train_7", "atlanta_8"),     # 36z, 4 AHU, U=2.08, occ=1 (Rank #9: Leakiest Envelope Nov!)
]


def _audit_one(args: tuple[str, str, int]) -> dict[str, Any]:
    building, weather, num_steps = args
    t0 = time.time()
    scenario_dir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / building / weather
    env = load_hybrid_environment(scenario_dir / "config.gin")
    env.metrics_path = None

    meta = create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    pol = RefinedBreakthroughPolicy(meta, action_spec)
    obs, _ = env.reset()

    rf = env.reward_function
    wp = float(rf._productivity_weight)
    we = float(rf._energy_cost_weight)
    wc = float(rf._carbon_emission_weight)
    w_sum = wp + we + wc

    sim = env.building.simulator
    hvac = sim._hvac
    ahus = hvac.air_handler._ahus
    vavs = hvac._vavs
    hws = hvac.hot_water_system

    # Map policy zone index <-> simulator zone_id & VAV
    ahu_id_to_idx = {ahu_name: idx for idx, ahu_name in enumerate(pol.ahus)}
    zone_idx_map: dict[str, int] = {}
    for idx, zname in enumerate(pol.zones):
        zone_idx_map[zname] = idx
        zone_idx_map[zname.replace("VAV_", "room_")] = idx
        digits = "".join(ch for ch in zname if ch.isdigit())
        if digits:
            zone_idx_map[f"room_{digits}"] = idx

    vav_by_zidx: dict[int, Any] = {}
    for vid, vav in vavs.items():
        if vid in zone_idx_map:
            vav_by_zidx[zone_idx_map[vid]] = vav

    # Totals
    total_loss = 0.0
    loss_prod = 0.0
    loss_elec = 0.0   # cost + carbon
    loss_gas = 0.0    # cost + carbon
    loss_fan = 0.0
    loss_chill = 0.0
    loss_pump = 0.0

    # (A) Smart AHU Gating metrics
    a_marginal_gas_elec_loss = 0.0       # Energy+carbon loss on AHU-ON steps with <=3 zones & off-drift < 0.30 K
    a_marginal_gas_only_loss = 0.0       # Gas+carbon portion of those marginal AHU-ON steps
    a_net_arbitrage_gain = 0.0           # Exact 1-step net savings max(0, ahu_energy_loss - counterfactual_off_prod_loss)
    a_oa_tax_loss_total = 0.0            # Total mandatory 30% OA thermal tax (heating + hot-ambient cooling) in reward units
    a_ahu_on_total = 0
    a_ahu_on_marginal = 0

    # (B) Multi-hour Thermal Storage / Peak TOU & COP metrics
    b_peak_12_19_elec_loss = 0.0         # Elec cost + carbon during 12:00-19:00 ($0.20 + peak carbon)
    b_mid_06_12_elec_loss = 0.0          # Elec cost + carbon during 06:00-12:00 ($0.18)
    b_off_19_06_elec_loss = 0.0          # Elec cost + carbon during 19:00-06:00 ($0.16)
    b_peak_chill_loss = 0.0
    b_peak_fan_loss = 0.0
    b_noon_band_headroom_k_sum = 0.0     # Unused cooling buffer (T_mean - comfort_low) at 12:00 on cooling days
    b_noon_cool_days = 0
    b_shiftable_est_loss = 0.0           # Estimated net reward savings from TOU+Carbon+OA-COP pre-cooling/pre-heating

    # (C) Online Schedule & Empty-Zone / Empty-AHU Learning metrics
    c_empty_bldg_energy_loss = 0.0       # Energy+carbon burned when O_tot == 0 (pre-cond + empty standby)
    c_empty_ahu_energy_loss = 0.0        # Energy+carbon burned on running AHUs that have 0 true occupants while O_tot > 0!
    c_empty_ahu_steps = 0
    c_unocc_zone_air_reheat_loss = 0.0   # Proportional coil + damper>0.10 conditioning loss spent on O_z == 0 zones (when AHU has >=1 occ)
    c_unocc_zone_am_loss = 0.0           # Morning (<12:00) empty-zone conditioning loss
    c_unocc_zone_pm_loss = 0.0           # Afternoon (>=12:00) un-released empty-zone conditioning loss

    # (D) Boundary Transitions & Tank / Shared-Pump Residuals (after V2.5)
    d_prod_morning_0555_0700 = 0.0       # Residual comfort loss in [05:55, 07:00]
    d_prod_midday_0700_1800 = 0.0        # Residual comfort loss in [07:00, 18:00]
    d_prod_evening_1800_1900 = 0.0       # Residual comfort loss in [18:00, 19:00]
    d_prod_cold_loss = 0.0
    d_prod_hot_loss = 0.0
    d_tank_dissipation_loss = 0.0        # Boiler tank standing dissipation converted to gas reward units
    d_shared_pump_excess_loss = 0.0      # Excess pump loss when shared pressure > 4.5 bar due to 1-2 bottleneck valves
    d_eod_stranded_tank_kwh = 0.0        # Tank heat above 312 K left at 19:00 when heating ends

    c_lo_band, c_hi_band = pol.comfort
    steps_run = 0
    prev_now_comfort = False

    for step_idx in range(num_steps):
        hour, day = pol._clock(obs)
        reading_pre = pol._zone_temperatures(obs)
        mass_pre = pol.mass.copy() if pol.mass is not None else reading_pre.copy()
        now_flag_pre = bool(obs[pol.now_col] > 0.5) if pol.now_col is not None else (pol.day_start <= hour < pol.day_end)
        load_pre = pol._mode_load(now_flag_pre).copy()
        gain_pre = pol.gain.copy()
        tie_pre = pol.coupling.copy()

        # Predicted floating temperature if AHU were OFF this step
        floating_off = (reading_pre + gain_pre * (load_pre + tie_pre * mass_pre)) / (1.0 + gain_pre * tie_pre)

        raw_action = pol.get_action(obs)
        action = validate_action(raw_action, action_spec)
        obs, reward, terminated, truncated, _ = env.step(action)
        steps_run += 1

        r_val = float(reward)
        step_total_loss = -r_val
        total_loss += step_total_loss

        reward_info, reward_resp = env.get_reward_info_and_response()
        start_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.start_timestamp)
        end_ts = conversion_utils.proto_to_pandas_timestamp(reward_info.end_timestamp)
        step_dt = (end_ts - start_ts).total_seconds()

        # Total electrical rates from reward_info + exact per-AHU split from live AHU devices
        p_fan_tot = 0.0
        p_chill_tot = 0.0
        for ah_info in reward_info.air_handler_reward_infos.values():
            p_fan_tot += float(ah_info.blower_electrical_energy_rate)
            p_chill_tot += abs(float(ah_info.air_conditioning_electrical_energy_rate))

        ambient_temp = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
        recirc_temps = sim._recirculation_temps(sim.building.get_zone_average_temps())
        ahu_fan_w = np.zeros(pol.na)
        ahu_chill_w = np.zeros(pol.na)
        for a_i, ahu in enumerate(ahus):
            short_id = ahu.device_id().replace("ahs_", "")
            idx_a = ahu_id_to_idx.get(short_id, a_i)
            rt = float(recirc_temps.get(ahu.device_id(), 295.0))
            if ahu.run_command == smart_device.RunStatus.ON:
                ahu_fan_w[idx_a] = float(ahu.compute_intake_fan_energy_rate() + ahu.compute_exhaust_fan_energy_rate())
                ahu_chill_w[idx_a] = abs(float(ahu.compute_cooling_electrical_energy_rate(rt, ambient_temp)))

        # Normalize per-AHU arrays to exact reward_info totals so sum matches 100.000%
        if float(np.sum(ahu_fan_w)) > 1e-9:
            ahu_fan_w *= p_fan_tot / float(np.sum(ahu_fan_w))
        if float(np.sum(ahu_chill_w)) > 1e-9:
            ahu_chill_w *= p_chill_tot / float(np.sum(ahu_chill_w))

        p_fan = p_fan_tot
        p_chill = p_chill_tot
        p_pump = 0.0
        p_gas = 0.0
        for b_info in reward_info.boiler_reward_infos.values():
            p_pump += float(b_info.pump_electrical_energy_rate)
            p_gas += float(b_info.natural_gas_heating_energy_rate)
        p_elec = p_fan + p_chill + p_pump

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
        step_elec_loss = ((c_elec / c_max if c_max > 0 else 0.0) * we + (g_elec / g_max if g_max > 0 else 0.0) * wc) / w_sum
        step_gas_loss = ((c_gas / c_max if c_max > 0 else 0.0) * we + (g_gas / g_max if g_max > 0 else 0.0) * wc) / w_sum

        elec_loss_per_w = (step_elec_loss / p_elec) if p_elec > 1e-9 else (
            ((float(rf._electricity_energy_cost.cost(start_ts, end_ts, 1000.0)) / max(c_max, 1e-9)) * we
             + (float(rf._electricity_energy_cost.carbon(start_ts, end_ts, 1000.0)) / max(g_max, 1e-9)) * wc)
            / (w_sum * 1000.0)
        )
        gas_loss_per_w = (step_gas_loss / p_gas) if p_gas > 1e-9 else (
            ((float(rf._natural_gas_energy_cost.cost(start_ts, end_ts, 1000.0)) / max(c_max, 1e-9)) * we
             + (float(rf._natural_gas_energy_cost.carbon(start_ts, end_ts, 1000.0)) / max(g_max, 1e-9)) * wc)
            / (w_sum * 1000.0)
        )

        loss_prod += step_prod_loss
        loss_elec += step_elec_loss
        loss_gas += step_gas_loss
        loss_fan += p_fan * elec_loss_per_w
        loss_chill += p_chill * elec_loss_per_w
        loss_pump += p_pump * elec_loss_per_w

        # Ground-truth zone occupancies & temperatures at reward evaluation
        z_occ_true = np.zeros(pol.nz)
        z_temp_end = reading_pre.copy()
        sp_lo_now = c_lo_band
        sp_hi_now = c_hi_band
        for zid, zinfo in reward_info.zone_reward_infos.items():
            sp_lo_now = float(zinfo.heating_setpoint_temperature)
            sp_hi_now = float(zinfo.cooling_setpoint_temperature)
            zidx = zone_idx_map.get(zid, -1)
            if zidx >= 0:
                z_occ_true[zidx] = float(zinfo.average_occupancy)
                z_temp_end[zidx] = float(zinfo.zone_air_temperature)

        tot_occ = float(np.sum(z_occ_true))
        is_scored_comfort = abs(sp_lo_now - c_lo_band) < 0.5 and abs(sp_hi_now - c_hi_band) < 0.5

        # Per-zone coil heat & airflow delivered this step
        ambient_temp = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
        recirc_temps = sim._recirculation_temps(sim.building.get_zone_average_temps())
        water_t = float(hws.supply_water_temperature_sensor)
        dp_bar = float(hws.differential_pressure_setpoint)

        z_reheat_w = np.zeros(pol.nz)
        z_flow = np.zeros(pol.nz)
        z_min_flow = np.zeros(pol.nz)
        ahu_supply_t = np.full(pol.na, ambient_temp)
        ahu_recirc_t = np.full(pol.na, 295.0)
        ahu_oa_frac = np.zeros(pol.na)

        for a_i, ahu in enumerate(ahus):
            short_id = ahu.device_id().replace("ahs_", "")
            idx_a = ahu_id_to_idx.get(short_id, a_i)
            rt = float(recirc_temps.get(ahu.device_id(), 295.0))
            ahu_recirc_t[idx_a] = rt
            if ahu.run_command == smart_device.RunStatus.ON:
                ahu_supply_t[idx_a] = float(ahu.get_supply_air_temp(rt, ambient_temp))
                ahu_oa_frac[idx_a] = 1.0 - float(ahu.recirculation)

        for zidx, vav in vav_by_zidx.items():
            a_i = int(pol.zone_ahu[zidx])
            if action["discrete_action"][a_i] == 1:
                fl = float(vav.flow_rate_demand)
                z_flow[zidx] = fl
                p_st = max(float(vav.air_handler.supply_air_static_pressure_sensor), 200.0)
                z_min_flow[zidx] = 0.10 * float(vav.max_air_flow_rate) * math.sqrt(p_st / 2000.0) * float(vav.supply_air_flow_ratio)
                z_reheat_w[zidx] = float(vav.compute_reheat_energy_rate(ahu_supply_t[a_i], water_t))

        tot_reheat_w = float(np.sum(z_reheat_w))

        # --- (A) Smart AHU Gating & Mandatory 30% OA Tax ---
        for a_i, group in enumerate(pol.members):
            if not group.size or action["discrete_action"][a_i] == 0:
                continue
            a_ahu_on_total += 1
            ahu_reheat_share = float(np.sum(z_reheat_w[group])) / max(tot_reheat_w, 1e-9) if tot_reheat_w > 10.0 else 0.0
            ahu_gas_loss = step_gas_loss * ahu_reheat_share
            ahu_pump_loss = (p_pump * elec_loss_per_w) * ahu_reheat_share
            ahu_elec_loss = (ahu_fan_w[a_i] + ahu_chill_w[a_i]) * elec_loss_per_w + ahu_pump_loss
            ahu_tot_energy_loss = ahu_elec_loss + ahu_gas_loss

            # OA thermal tax on this running AHU
            q_air_ahu = float(np.sum(z_flow[group]))
            oa_flow = q_air_ahu * ahu_oa_frac[a_i]
            dt_oa = ahu_recirc_t[a_i] - ambient_temp
            if dt_oa > 0.5 and (ahu_gas_loss > 0.0 or float(np.sum(z_reheat_w[group])) > 10.0):
                # Heating cold outdoor air up to return temp
                oa_heat_w = oa_flow * 1.2 * 1006.0 * dt_oa
                a_oa_tax_loss_total += min(ahu_gas_loss, oa_heat_w * gas_loss_per_w)
            elif dt_oa < -0.5 and ahu_chill_w[a_i] > 10.0:
                # Cooling hot outdoor air (> T_ret) down to return temp via chiller COP=3.5
                oa_cool_elec_w = oa_flow * 1.2 * 1006.0 * (-dt_oa) / 3.5
                a_oa_tax_loss_total += min(ahu_chill_w[a_i] * elec_loss_per_w, oa_cool_elec_w * elec_loss_per_w)

            if is_scored_comfort:
                fl_g = floating_off[group]
                drifts = np.maximum(0.0, np.maximum(c_lo_band - fl_g, fl_g - c_hi_band))
                n_viol = int(np.sum(drifts > 1e-3))
                max_drift = float(np.max(drifts))
                if n_viol <= 3 and max_drift < 0.30:
                    a_ahu_on_marginal += 1
                    a_marginal_gas_elec_loss += ahu_tot_energy_loss
                    a_marginal_gas_only_loss += ahu_gas_loss

                # Counterfactual true comfort loss on AHU a if turned OFF for this 1 step
                if tot_occ > 0.0:
                    occ_g = z_occ_true[group]
                    cf_shortfall = np.where(drifts <= 5.0, drifts / 5.0, 1.0 + ((drifts - 5.0) / 5.0) ** 2)
                    cf_prod_loss = (wp / w_sum) * float(np.sum(occ_g * cf_shortfall)) / tot_occ
                else:
                    cf_prod_loss = 0.0
                if ahu_tot_energy_loss > cf_prod_loss and max_drift < 0.45:
                    a_net_arbitrage_gain += (ahu_tot_energy_loss - cf_prod_loss)

        # --- (B) Multi-Hour Thermal Storage / TOU + Carbon + COP Shift ---
        h_st = start_ts.hour
        if 12 <= h_st < 19:
            b_peak_12_19_elec_loss += step_elec_loss
            b_peak_chill_loss += p_chill * elec_loss_per_w
            b_peak_fan_loss += p_fan * elec_loss_per_w
            # Estimate net pre-cooling arbitrage on peak chiller + high-pressure fan:
            # Shifting 1 kWh thermal from 12-19 peak (20c, 102g, high T_out & P_st) to morning/night saves ~24-38%
            b_shiftable_est_loss += 0.28 * (p_chill * elec_loss_per_w) + 0.18 * max(0.0, p_fan - 0.35 * p_fan) * elec_loss_per_w
        elif 6 <= h_st < 12:
            b_mid_06_12_elec_loss += step_elec_loss
        else:
            b_off_19_06_elec_loss += step_elec_loss

        if h_st == 12 and start_ts.minute == 0 and is_scored_comfort:
            if ambient_temp > 294.0 or p_chill > 500.0:
                b_noon_band_headroom_k_sum += max(0.0, float(np.mean(z_temp_end)) - c_lo_band)
                b_noon_cool_days += 1

        # --- (C) Online Schedule & Empty-Zone / Empty-AHU Learning ---
        step_energy_total = step_elec_loss + step_gas_loss
        if tot_occ <= 0.0:
            c_empty_bldg_energy_loss += step_energy_total
        else:
            for a_i, group in enumerate(pol.members):
                if not group.size or action["discrete_action"][a_i] == 0:
                    continue
                occ_ahu = float(np.sum(z_occ_true[group]))
                ahu_reheat_share = float(np.sum(z_reheat_w[group])) / max(tot_reheat_w, 1e-9) if tot_reheat_w > 10.0 else 0.0
                ahu_tot_e_loss = (ahu_fan_w[a_i] + ahu_chill_w[a_i]) * elec_loss_per_w + (step_gas_loss + p_pump * elec_loss_per_w) * ahu_reheat_share
                if occ_ahu <= 0.0:
                    # Entire AHU has ZERO occupants right now while running!
                    c_empty_ahu_steps += 1
                    c_empty_ahu_energy_loss += ahu_tot_e_loss
                else:
                    # AHU has >= 1 occupied zone; measure active conditioning (reheat + above-floor airflow) spent on O_z == 0 zones!
                    empty_mask = z_occ_true[group] <= 0.0
                    if np.any(empty_mask):
                        empty_reheat_share = float(np.sum(z_reheat_w[group][empty_mask])) / max(tot_reheat_w, 1e-9) if tot_reheat_w > 10.0 else 0.0
                        above_floor_all = float(np.sum(np.maximum(0.0, z_flow[group] - z_min_flow[group])))
                        above_floor_emp = float(np.sum(np.maximum(0.0, z_flow[group][empty_mask] - z_min_flow[group][empty_mask])))
                        air_emp_share = (above_floor_emp / max(float(np.sum(z_flow[group])), 1e-9)) if above_floor_all > 1e-6 else 0.0
                        z_emp_loss = (
                            empty_reheat_share * (step_gas_loss + p_pump * elec_loss_per_w)
                            + air_emp_share * (ahu_fan_w[a_i] + ahu_chill_w[a_i]) * elec_loss_per_w
                        )
                        c_unocc_zone_air_reheat_loss += z_emp_loss
                        if h_st < 12:
                            c_unocc_zone_am_loss += z_emp_loss
                        else:
                            c_unocc_zone_pm_loss += z_emp_loss

        # --- (D) Boundary Transitions & Hot-Water Tank / Shared-Pump Residuals ---
        if step_prod_loss > 0.0:
            if hour < 7.0 or hour >= 19.0:
                d_prod_morning_0555_0700 += step_prod_loss
            elif hour >= 18.0:
                d_prod_evening_1800_1900 += step_prod_loss
            else:
                d_prod_midday_0700_1800 += step_prod_loss

            cold_v = float(np.sum(z_occ_true * np.maximum(0.0, sp_lo_now - z_temp_end)))
            hot_v = float(np.sum(z_occ_true * np.maximum(0.0, z_temp_end - sp_hi_now)))
            if cold_v + hot_v > 1e-9:
                d_prod_cold_loss += step_prod_loss * (cold_v / (cold_v + hot_v))
                d_prod_hot_loss += step_prod_loss * (hot_v / (cold_v + hot_v))

        tank_diss_w = float(hws.compute_thermal_dissipation_rate(water_t, ambient_temp))
        if p_gas > 10.0 or water_t > 312.0:
            d_tank_dissipation_loss += tank_diss_w * gas_loss_per_w

        if dp_bar > 5.0 and p_pump > 10.0:
            # Excess pump power above 4.5 bar design head
            d_shared_pump_excess_loss += p_pump * ((dp_bar - 4.5) / dp_bar) * elec_loss_per_w

        if prev_now_comfort and not is_scored_comfort and water_t > 312.0:
            d_eod_stranded_tank_kwh += pol.TANK_KWH_PER_K * (water_t - 312.0)
        prev_now_comfort = is_scored_comfort

        if terminated or truncated:
            break

    inv_s = 1.0 / max(steps_run, 1)
    return {
        "scenario": f"{building}/{weather}",
        "nz": pol.nz,
        "na": pol.na,
        "steps": steps_run,
        "elapsed_s": round(time.time() - t0, 1),
        "guarded_steps": int(pol.stats.get("guarded_steps", 0)),
        "total_loss": total_loss,
        "kaggle_per_step": total_loss * inv_s,
        "components_per_step": {
            "prod": loss_prod * inv_s,
            "elec": loss_elec * inv_s,
            "gas": loss_gas * inv_s,
            "fan": loss_fan * inv_s,
            "chill": loss_chill * inv_s,
            "pump": loss_pump * inv_s,
        },
        "components_pct": {
            "prod": 100.0 * loss_prod / max(total_loss, 1e-9),
            "elec": 100.0 * loss_elec / max(total_loss, 1e-9),
            "gas": 100.0 * loss_gas / max(total_loss, 1e-9),
        },
        "A_ahu_gating": {
            "ahu_on_marginal_pct": 100.0 * a_ahu_on_marginal / max(a_ahu_on_total, 1),
            "marginal_energy_pct_of_total": 100.0 * a_marginal_gas_elec_loss / max(total_loss, 1e-9),
            "marginal_gas_pct_of_gas": 100.0 * a_marginal_gas_only_loss / max(loss_gas, 1e-9),
            "oa_tax_pct_of_total": 100.0 * a_oa_tax_loss_total / max(total_loss, 1e-9),
            "oa_tax_per_step": a_oa_tax_loss_total * inv_s,
            "marginal_energy_per_step": a_marginal_gas_elec_loss * inv_s,
            "net_1step_arbitrage_per_step": a_net_arbitrage_gain * inv_s,
            "net_1step_arbitrage_pct": 100.0 * a_net_arbitrage_gain / max(total_loss, 1e-9),
        },
        "B_mpc_storage": {
            "peak_12_19_pct_of_elec": 100.0 * b_peak_12_19_elec_loss / max(loss_elec, 1e-9),
            "peak_12_19_pct_of_total": 100.0 * b_peak_12_19_elec_loss / max(total_loss, 1e-9),
            "peak_12_19_per_step": b_peak_12_19_elec_loss * inv_s,
            "peak_chill_per_step": b_peak_chill_loss * inv_s,
            "mid_06_12_per_step": b_mid_06_12_elec_loss * inv_s,
            "off_19_06_per_step": b_off_19_06_elec_loss * inv_s,
            "mean_noon_unused_band_k": b_noon_band_headroom_k_sum / max(b_noon_cool_days, 1),
            "est_shift_savings_per_step": b_shiftable_est_loss * inv_s,
            "est_shift_savings_pct": 100.0 * b_shiftable_est_loss / max(total_loss, 1e-9),
        },
        "C_schedule_occupancy": {
            "empty_bldg_energy_pct": 100.0 * c_empty_bldg_energy_loss / max(total_loss, 1e-9),
            "empty_bldg_per_step": c_empty_bldg_energy_loss * inv_s,
            "empty_ahu_steps": c_empty_ahu_steps,
            "empty_ahu_energy_pct": 100.0 * c_empty_ahu_energy_loss / max(total_loss, 1e-9),
            "empty_ahu_per_step": c_empty_ahu_energy_loss * inv_s,
            "unocc_zone_active_pct": 100.0 * c_unocc_zone_air_reheat_loss / max(total_loss, 1e-9),
            "unocc_zone_active_per_step": c_unocc_zone_air_reheat_loss * inv_s,
            "unocc_zone_am_per_step": c_unocc_zone_am_loss * inv_s,
            "unocc_zone_pm_per_step": c_unocc_zone_pm_loss * inv_s,
            "total_occ_waste_pct": 100.0 * (c_empty_ahu_energy_loss + c_unocc_zone_air_reheat_loss) / max(total_loss, 1e-9),
            "total_occ_waste_per_step": (c_empty_ahu_energy_loss + c_unocc_zone_air_reheat_loss) * inv_s,
        },
        "D_boundary_tank_pump": {
            "prod_morning_per_step": d_prod_morning_0555_0700 * inv_s,
            "prod_midday_per_step": d_prod_midday_0700_1800 * inv_s,
            "prod_evening_per_step": d_prod_evening_1800_1900 * inv_s,
            "prod_cold_per_step": d_prod_cold_loss * inv_s,
            "prod_hot_per_step": d_prod_hot_loss * inv_s,
            "tank_diss_per_step": d_tank_dissipation_loss * inv_s,
            "shared_pump_excess_per_step": d_shared_pump_excess_loss * inv_s,
            "eod_stranded_tank_kwh": round(d_eod_stranded_tank_kwh, 1),
            "residual_total_pct": 100.0 * (d_prod_morning_0555_0700 + d_prod_evening_1800_1900 + d_shared_pump_excess_loss + 0.5 * d_tank_dissipation_loss) / max(total_loss, 1e-9),
            "residual_total_per_step": (d_prod_morning_0555_0700 + d_prod_evening_1800_1900 + d_shared_pump_excess_loss + 0.5 * d_tank_dissipation_loss) * inv_s,
        },
        "night_flush_ahu_steps": int(pol.stats.get("night_flush_ahu_steps", 0)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    tasks = [(b, w, args.steps) for b, w in EXTENDED_8_SCENARIOS]
    print(f"Running V4 Breakthrough Headroom Audit across {len(tasks)} scenarios ({args.steps} steps, {args.workers} workers)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_audit_one, tasks))

    out_path = PROJECT_ROOT / "v4_headroom_audit.json"
    out_path.write_text(json.dumps({"steps": args.steps, "wall_s": round(time.time() - t0, 1), "results": results}, indent=2), encoding="utf-8")

    print("\n" + "=" * 124)
    print(f"V4 BREAKTHROUGH & GENERALIZATION HEADROOM AUDIT ({args.steps} steps, Kaggle units = |reward|/step)")
    print("=" * 124)
    for r in results:
        c = r["components_per_step"]
        a = r["A_ahu_gating"]
        b = r["B_mpc_storage"]
        co = r["C_schedule_occupancy"]
        d = r["D_boundary_tank_pump"]
        print(
            f"[{r['scenario']:28s}] Kaggle={r['kaggle_per_step']:.5f}/step "
            f"(Prod={c['prod']:.5f} Elec={c['elec']:.5f} Gas={c['gas']:.5f}) | "
            f"A_marg={a['marginal_energy_pct_of_total']:4.1f}%(net {a['net_1step_arbitrage_pct']:4.1f}%) OA={a['oa_tax_pct_of_total']:4.1f}% | "
            f"B_pk12_19={b['peak_12_19_pct_of_elec']:4.1f}%e(est {b['est_shift_savings_pct']:4.1f}%) | "
            f"C_empBldg={co['empty_bldg_energy_pct']:4.1f}% empAHU+Z={co['total_occ_waste_pct']:4.1f}% | "
            f"D_res={d['residual_total_pct']:4.1f}% | t={r['elapsed_s']:.0f}s",
            flush=True,
        )

    mean_4 = float(np.mean([r["kaggle_per_step"] for r in results[:4]]))
    mean_8 = float(np.mean([r["kaggle_per_step"] for r in results]))
    print("-" * 124)
    print(f"Old 4-Scenario Mean = {mean_4:.5f}/step  |  Extended 8-Scenario Mean = {mean_8:.5f}/step (Kaggle target scale ~0.00946/step)")
    print(f"Saved full JSON audit to {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
