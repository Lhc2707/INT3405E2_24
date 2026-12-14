#!/usr/bin/env python3
"""Fast targeted root-cause tracer for V2 gaps (Step 1 of V2.5):
1. `building_train_2/denver_8`: Hourly & mechanism attribution of Comfort (`prod_loss`).
2. `building_train_4/phoenix_8` & `building_train_1/atlanta_2`: Exact gate-by-gate
   rejection counts for `_night_flush_plan()` during cool nights (`T_out < T_mass - 2 K`).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import argparse
import concurrent.futures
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
from smart_buildings.evaluate import (  # noqa: E402
    DEFAULT_SCENARIOS_DIR,
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)


def _trace_scenario(args: tuple[str, str, int]) -> dict[str, Any]:
    building, weather, num_steps = args
    t0 = time.time()
    scenario_dir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / building / weather
    env = load_hybrid_environment(scenario_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    pol = BreakthroughPhysicsPolicy(meta, action_spec)
    obs, _ = env.reset()

    rf = env.reward_function
    wp = float(rf._productivity_weight)
    we = float(rf._energy_cost_weight)
    wc = float(rf._carbon_emission_weight)
    w_sum = wp + we + wc

    sim = env.building.simulator
    hvac = sim._hvac
    hws = hvac.hot_water_system

    # Map zone_id in reward_info to policy zone index
    # In simulator, zone_reward_infos keys are room names or VAV names; match via pol.zones
    zone_index_map: dict[str, int] = {}
    for idx, zname in enumerate(pol.zones):
        zone_index_map[zname] = idx
        zone_index_map[zname.replace("VAV_", "room_")] = idx
        # Also match trailing integer if needed
        digits = "".join(ch for ch in zname if ch.isdigit())
        if digits:
            zone_index_map[f"room_{digits}"] = idx
            zone_index_map[f"zone_{digits}"] = idx

    total_prod_loss = 0.0
    hour_bucket_prod = defaultdict(float)
    mech_prod = defaultdict(float)
    mech_ColdHot = defaultdict(float)
    top_events = []

    # Night flush gate counters (across all off-hour AHU-steps where outside < mean_mass - 2.0)
    nf_candidates = 0
    nf_weekday_0_5 = 0
    gate_fail_first = defaultdict(int)
    gate_fail_indep = defaultdict(int)
    nf_fired = 0
    nf_samples_0_5 = []

    c_lo_band, c_hi_band = pol.comfort

    for step_idx in range(num_steps):
        hour, day = pol._clock(obs)

        # Pre-step snapshot for Night Flush gate audit
        reading_pre = pol._zone_temperatures(obs)
        mass_pre = pol.mass if pol.mass is not None else reading_pre
        raw_now = bool(obs[pol.now_col] > 0.5) if pol.now_col is not None else (pol.day_start <= hour < pol.day_end)
        outside_pre = np.array([
            pol._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in pol.outside_col
        ])
        water_pre = pol._kelvin(obs[pol.water_col], "supply_water_temperature_sensor", 330.0) if pol.water_col is not None else 330.0

        nf_before = int(pol.stats.get("night_flush_ahu_steps", 0))
        raw_action = pol.get_action(obs)
        nf_after = int(pol.stats.get("night_flush_ahu_steps", 0))
        nf_step_fired = nf_after - nf_before
        nf_fired += nf_step_fired

        # Audit Night Flush gates when not raw_now
        if not raw_now:
            wait = pol._hours_to_start(hour, day)
            for a, group in enumerate(pol.members):
                if not group.size:
                    continue
                t_g = reading_pre[group]
                m_g = mass_pre[group]
                out_a = float(outside_pre[a])
                mean_m = float(np.mean(m_g))
                mean_t = float(np.mean(t_g))
                if out_a < mean_m - 2.0:
                    nf_candidates += 1
                    g_hour = not (1.0 <= hour <= 5.0)
                    g_wait = wait > 5.5
                    g_ewma_abs = pol.recent_cool_ewma < 6000.0
                    g_ewma_rat = pol.recent_cool_ewma < 4.5 * pol.recent_heat_ewma
                    g_mass_hi = mean_m <= c_hi_band - 0.5
                    g_temp_hi = mean_t <= c_hi_band - 0.5
                    g_dt6 = (out_a >= mean_m - 6.0) or (out_a >= mean_t - 6.0)
                    g_tout_lo = out_a < 285.5
                    g_min_t = float(np.min(t_g)) <= c_lo_band + 1.6
                    want_f = (t_g > c_hi_band - 0.35) & (m_g > c_hi_band - 0.45) & (t_g > out_a + 6.0)
                    g_half = int(np.sum(want_f)) < max(1, group.size // 2)

                    if not g_wait and (0.0 <= hour <= 5.5):
                        nf_weekday_0_5 += 1
                        for gname, gfail in [
                            ("1_hour_1_to_5", g_hour),
                            ("3_cool_ewma<6000", g_ewma_abs),
                            ("4_cool<4.5*heat_ewma", g_ewma_rat),
                            ("5_mean_mass<=hi-0.5", g_mass_hi),
                            ("6_mean_temp<=hi-0.5", g_temp_hi),
                            ("7_dT<6.0K", g_dt6),
                            ("8_Tout<285.5K", g_tout_lo),
                            ("9_min_temp<=lo+1.6", g_min_t),
                            ("10_half_zones_want", g_half),
                        ]:
                            if gfail:
                                gate_fail_indep[gname] += 1
                        if len(nf_samples_0_5) < 5000:
                            nf_samples_0_5.append((
                                pol.recent_cool_ewma,
                                pol.recent_heat_ewma,
                                mean_m,
                                mean_t,
                                out_a,
                            ))

                    # First blocking gate
                    for gname, gfail in [
                        ("1_hour_not_1_5", g_hour),
                        ("2_weekend_wait>5.5", g_wait),
                        ("3_cool_ewma<6000", g_ewma_abs),
                        ("4_cool<4.5*heat_ewma", g_ewma_rat),
                        ("5_mean_mass<=hi-0.5", g_mass_hi),
                        ("6_mean_temp<=hi-0.5", g_temp_hi),
                        ("7_dT<6.0K", g_dt6),
                        ("8_Tout<285.5K", g_tout_lo),
                        ("9_min_temp<=lo+1.6", g_min_t),
                        ("10_half_zones_want", g_half),
                    ]:
                        if gfail:
                            gate_fail_first[gname] += 1
                            break

        action = validate_action(raw_action, action_spec)
        obs, reward, terminated, truncated, _ = env.step(action)
        reward_info, reward_resp = env.get_reward_info_and_response()

        step_prod_loss = (-float(reward_resp.normalized_productivity_regret)) * wp / w_sum
        total_prod_loss += step_prod_loss

        if step_prod_loss > 1e-6:
            # Bucket by hour of day (using pre-step hour which corresponds to [hour, hour+5m])
            if hour < 6.0 - 0.02 or hour >= 19.0 - 0.01:
                hb = "off_hours_boundary"
            elif hour < 7.0:
                hb = "06:00-07:00"
            elif hour < 9.0:
                hb = "07:00-09:00"
            elif hour < 13.0:
                hb = "09:00-13:00"
            elif hour < 17.0:
                hb = "13:00-17:00"
            elif hour < 18.0:
                hb = "17:00-18:00"
            else:
                hb = "18:00-19:00"
            hour_bucket_prod[hb] += step_prod_loss

            # Attribute across violating occupied zones
            z_weights = []
            z_causes = []
            z_dirs = []
            disc_ahus = action["discrete_action"][: pol.na]
            dampers_dec = (action["continuous_action"][pol.damper_slot] + 1.0) * 0.5
            valves_dec = (action["continuous_action"][pol.valve_slot] + 1.0) * 0.5

            for zid, zinfo in reward_info.zone_reward_infos.items():
                z_occ = float(zinfo.average_occupancy)
                if z_occ <= 0.0:
                    continue
                zt = float(zinfo.zone_air_temperature)
                sp_lo = float(zinfo.heating_setpoint_temperature)
                sp_hi = float(zinfo.cooling_setpoint_temperature)
                viol_cold = max(0.0, sp_lo - zt)
                viol_hot = max(0.0, zt - sp_hi)
                viol = viol_cold + viol_hot
                if viol <= 1e-4:
                    continue

                zidx = zone_index_map.get(zid, -1)
                zdir = "COLD" if viol_cold >= viol_hot else "HOT"
                if zidx < 0:
                    cause = "unmapped"
                else:
                    a_idx = int(pol.zone_ahu[zidx])
                    ahu_on = int(disc_ahus[a_idx]) == 1
                    is_rel = bool(pol.released[zidx])
                    is_part = bool(pol.partial_left[zidx])
                    damp = float(dampers_dec[zidx])
                    valv = float(valves_dec[zidx])

                    if is_rel:
                        cause = "false_released_zone"
                    elif not ahu_on:
                        cause = f"ahu_OFF_cost_tradeoff(part={int(is_part)})"
                    elif zdir == "COLD":
                        if hour < 7.5 and water_pre < 342.0:
                            cause = "morning_water_cold_or_late_JIT"
                        elif hour < 7.5:
                            cause = "morning_late_JIT_max_water"
                        elif water_pre < 335.0 and valv > 0.85:
                            cause = "daytime_water_target_too_low_or_tank_coast"
                        elif damp >= 0.95 and valv >= 0.95:
                            cause = "heating_saturated_max_damper_valve"
                        else:
                            cause = f"under_heated_dispatch(part={int(is_part)},d={damp:.2f},v={valv:.2f},w={water_pre:.0f})"
                    else:
                        if damp < 0.85:
                            cause = f"under_cooled_dispatch_or_reheat_fight(part={int(is_part)},d={damp:.2f})"
                        else:
                            cause = "cooling_saturated"

                z_weights.append(z_occ * viol)
                z_causes.append(cause)
                z_dirs.append(zdir)

            w_tot = sum(z_weights)
            if w_tot > 0:
                for zw, zc, zd in zip(z_weights, z_causes, z_dirs):
                    share = step_prod_loss * (zw / w_tot)
                    mech_prod[zc] += share
                    mech_ColdHot[zd] += share
            else:
                mech_prod["other"] += step_prod_loss

            if len(top_events) < 25 or step_prod_loss > min(e[0] for e in top_events):
                top_events.append((
                    step_prod_loss,
                    step_idx,
                    round(hour, 2),
                    day,
                    float(reward_resp.total_occupancy),
                    round(water_pre, 1),
                    round(float(np.mean(outside_pre)), 1),
                    int(np.sum(pol.released)),
                    int(np.sum(disc_ahus)),
                    z_causes[:3],
                ))
                top_events.sort(key=lambda x: -x[0])
                del top_events[15:]

        if terminated or truncated:
            break

    nf_stats_summary = {}
    if nf_samples_0_5:
        arr = np.array(nf_samples_0_5)
        nf_stats_summary = {
            "cool_ewma_p50_p90": [round(float(np.percentile(arr[:, 0], 50)), 1), round(float(np.percentile(arr[:, 0], 90)), 1)],
            "heat_ewma_p50_p90": [round(float(np.percentile(arr[:, 1], 50)), 1), round(float(np.percentile(arr[:, 1], 90)), 1)],
            "mean_mass_p50_p90": [round(float(np.percentile(arr[:, 2], 50)), 2), round(float(np.percentile(arr[:, 2], 90)), 2)],
            "mean_temp_p50_p90": [round(float(np.percentile(arr[:, 3], 50)), 2), round(float(np.percentile(arr[:, 3], 90)), 2)],
            "Tout_p10_p50_p90": [
                round(float(np.percentile(arr[:, 4], 10)), 2),
                round(float(np.percentile(arr[:, 4], 50)), 2),
                round(float(np.percentile(arr[:, 4], 90)), 2),
            ],
            "dT_mass_Tout_p50_p90": [
                round(float(np.percentile(arr[:, 2] - arr[:, 4], 50)), 2),
                round(float(np.percentile(arr[:, 2] - arr[:, 4], 90)), 2),
            ],
        }

    return {
        "scenario": f"{building}/{weather}",
        "steps": num_steps,
        "comfort_band": [c_lo_band, c_hi_band],
        "elapsed_s": round(time.time() - t0, 1),
        "total_prod_loss": round(total_prod_loss, 4),
        "hour_bucket_prod": {k: round(v, 4) for k, v in sorted(hour_bucket_prod.items())},
        "mech_ColdHot": {k: round(v, 4) for k, v in mech_ColdHot.items()},
        "mech_prod": {k: round(v, 4) for k, v in sorted(mech_prod.items(), key=lambda x: -x[1])},
        "top_events": top_events[:10],
        "nf_candidates_all_off": nf_candidates,
        "nf_weekday_0_to_5_5_candidates": nf_weekday_0_5,
        "nf_fired_ahu_steps": nf_fired,
        "nf_gate_fail_first": dict(sorted(gate_fail_first.items())),
        "nf_gate_fail_indep_0_5": dict(sorted(gate_fail_indep.items())),
        "nf_0_5_distributions": nf_stats_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4320)
    args = ap.parse_args()

    tasks = [
        ("building_train_2", "denver_8", args.steps),
        ("building_train_4", "phoenix_8", args.steps),
        ("building_train_1", "atlanta_2", args.steps),
    ]
    print(f"Tracing V2 gaps for {args.steps} steps across 3 scenarios...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        results = list(ex.map(_trace_scenario, tasks))

    import json
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
