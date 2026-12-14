#!/usr/bin/env python3
"""Quick headroom audit of BreakthroughPhysicsPolicy (V2) on the real simulator.

Runs V2 unchanged for N steps (default 864 = 3 days) in parallel on 3 scenarios
and measures 4 structural headroom indicators:
  1. Ventilation tax & excess airflow while heating (vs 308.15 K discharge cap).
  2. Airflow wasted at the hard VAV damper floor (min_damper_setting = 0.10).
  3. Duty-cycling (AHU PWM) headroom: AHUs ON at low load / pressure floor.
  4. Feasibility of windowed-innovation / CUSUM occupancy detection (0 vs 1 vs 2).

Read-only with respect to my_policy.py / my_policy_v2.py / notebooks.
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
import re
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
from smart_buildings.evaluate import (  # noqa: E402
    DEFAULT_SCENARIOS_DIR,
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.simulator import smart_device  # noqa: E402

SCENARIOS = [
    ("building_train_1", "atlanta_2"),
    ("building_train_2", "denver_8"),
    ("building_train_8", "fairbanks_8"),
]
RHO_CP = 1.2 * 1006.0
T_CAP = 308.15


def _num(name: str) -> int:
    m = re.search(r"(\d+)$", str(name))
    return int(m.group(1)) if m else -1


def _class_stats(feat: np.ndarray, occ: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in (0, 1, 2):
        v = feat[occ == c]
        out[c] = (float(np.mean(v)) if v.size else float("nan"),
                  float(np.std(v)) if v.size else float("nan"),
                  int(v.size))

    def pair(a: int, b: int):
        va, vb = feat[occ == a], feat[occ == b]
        if va.size < 20 or vb.size < 20:
            return float("nan"), float("nan")
        snr = (vb.mean() - va.mean()) / max(np.sqrt(0.5 * (va.var() + vb.var())), 1e-9)
        thr = 0.5 * (va.mean() + vb.mean())
        acc = 0.5 * (np.mean(va < thr) + np.mean(vb >= thr))
        return float(snr), float(acc)

    out["snr01"], out["acc01"] = pair(0, 1)
    out["snr12"], out["acc12"] = pair(1, 2)
    return out


def _audit(args: tuple[str, str, int]) -> dict[str, Any]:
    building, weather, steps = args
    t0 = time.time()
    sdir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / building / weather
    env = load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, sdir)
    spec = env.action_spec()
    pol = BreakthroughPhysicsPolicy(meta, spec)
    obs, _ = env.reset()

    sim = env.building.simulator
    hvac = sim._hvac
    ahus = hvac.air_handler._ahus
    vavs = hvac._vavs
    hws = hvac.hot_water_system
    dt = float(sim.time_step_sec)
    c_lo, c_hi = pol.comfort

    zidx = {_num(z): i for i, z in enumerate(pol.zones)}
    vav_list = [(v, zidx.get(_num(k), -1), v.air_handler.device_id()) for k, v in vavs.items()]
    ahu_vavs = {a.device_id(): [t for t in vav_list if t[2] == a.device_id()] for a in ahus}

    # Accumulators
    m = {
        "gas_steps": 0, "gas_kwh": 0.0, "coil_kwh": 0.0, "useful_kwh": 0.0, "vent_tax_kwh": 0.0,
        "tdis_wsum": 0.0, "tdis_w": 0.0, "rh_vav_steps": 0, "rh_near_cap": 0,
        "flow_rh": 0.0, "flow_rh_min": 0.0,
        "on_zone_steps": 0, "floor_noneed_zone_steps": 0, "flow_total": 0.0, "flow_floor_noneed": 0.0,
        "fan_kwh": 0.0, "fan_floor_noneed_kwh": 0.0, "vent_floor_noneed_kwh": 0.0,
        "ahu_on": 0, "ahu_low": 0, "ahu_pfloor": 0, "ahu_allfloor": 0, "ahu_pwm": 0,
        "fan_kwh_pwm": 0.0, "ahu_on_comfort": 0, "ahu_on_off_hours": 0,
    }
    nz = pol.nz
    E = np.zeros((steps, nz))
    OCC = np.full((steps, nz), -1, dtype=int)
    NOW = np.zeros(steps, dtype=bool)
    CNT = np.zeros(steps)
    DAYKEY = np.zeros(steps, dtype=int)

    for k in range(steps):
        hour, _ = pol._clock(obs)
        raw_action = pol.get_action(obs)
        if pol.innovation is not None and pol.sensitivity is not None:
            E[k] = pol.innovation / np.maximum(pol.sensitivity, 1e-12)
        NOW[k] = bool(obs[pol.now_col] > 0.5) if pol.now_col is not None else False
        CNT[k] = pol._occupant_count(obs) or 0.0
        DAYKEY[k] = int((k + 72) // 288)  # episode starts 06:00 -> day boundary at 06:00

        obs, _, term, trunc, _ = env.step(validate_action(raw_action, spec))
        rinfo, rresp = env.get_reward_info_and_response()
        for zid, zinfo in rinfo.zone_reward_infos.items():
            j = zidx.get(_num(zid), -1)
            if j >= 0:
                OCC[k, j] = int(round(float(zinfo.average_occupancy)))

        p_gas = sum(float(b.natural_gas_heating_energy_rate) for b in rinfo.boiler_reward_infos.values())
        t_out = float(sim._weather_controller.get_current_temp(sim._current_timestamp))
        water_t = float(hws.supply_water_temperature_sensor)
        heating = p_gas > 10.0
        if heating:
            m["gas_steps"] += 1
            m["gas_kwh"] += p_gas * dt / 3.6e6

        for a in ahus:
            if a.run_command != smart_device.RunStatus.ON:
                continue
            aid = a.device_id()
            group = ahu_vavs[aid]
            flows = np.array([v.flow_rate_demand for v, _, _ in group])
            temps = np.array([v.zone_air_temperature for v, _, _ in group])
            q_air = float(a.air_flow_rate)
            r = float(a.recirculation)
            p_st = float(a.supply_air_static_pressure_setpoint)
            fan_w = q_air * p_st * (2.0 - r) / float(a.fan_efficiency)
            t_ret = float(np.sum(flows * temps) / max(np.sum(flows), 1e-9))
            t_sup = float(a.get_supply_air_temp(t_ret, t_out))
            vent_w = RHO_CP * q_air * (1.0 - r) * max(t_ret - t_out, 0.0)

            m["ahu_on"] += 1
            m["fan_kwh"] += fan_w * dt / 3.6e6
            if NOW[k]:
                m["ahu_on_comfort"] += 1
            else:
                m["ahu_on_off_hours"] += 1
            load_frac = q_air / max(float(a.max_air_flow_rate), 1e-9)
            dampers = np.array([v.damper_setting for v, _, _ in group])
            all_floor = bool(np.all(dampers <= 0.1001))
            low = load_frac < 0.35
            pfloor = p_st <= 205.0
            m["ahu_low"] += int(low)
            m["ahu_pfloor"] += int(pfloor)
            m["ahu_allfloor"] += int(all_floor)
            if low and (pfloor or all_floor):
                m["ahu_pwm"] += 1
                m["fan_kwh_pwm"] += fan_w * dt / 3.6e6

            if heating:
                m["vent_tax_kwh"] += vent_w * dt / 3.6e6

            for (v, j, _), f, tz, d in zip(group, flows, temps, dampers):
                m["on_zone_steps"] += 1
                m["flow_total"] += f
                occ_z = OCC[k, j] if j >= 0 else -1
                no_need = (c_lo + 0.3 <= tz <= c_hi - 0.3) or (occ_z == 0)
                if d <= 0.1001 and no_need:
                    m["floor_noneed_zone_steps"] += 1
                    m["flow_floor_noneed"] += f
                    share = f / max(q_air, 1e-9)
                    m["fan_floor_noneed_kwh"] += fan_w * share * dt / 3.6e6
                    if heating:
                        m["vent_floor_noneed_kwh"] += vent_w * share * dt / 3.6e6
                if heating:
                    q_rh = float(v.compute_reheat_energy_rate(t_sup, water_t))
                    if q_rh > 50.0 and f > 1e-6:
                        t_dis = t_sup + q_rh / (RHO_CP * f)
                        useful = RHO_CP * f * (t_dis - tz)
                        m["coil_kwh"] += q_rh * dt / 3.6e6
                        m["useful_kwh"] += max(useful, 0.0) * dt / 3.6e6
                        m["tdis_wsum"] += t_dis * f
                        m["tdis_w"] += f
                        m["rh_vav_steps"] += 1
                        m["rh_near_cap"] += int(t_dis >= T_CAP - 0.5)
                        f_floor = 0.1 * float(v.max_air_flow_rate) * np.sqrt(200.0 / 2000.0)
                        f_min = max(max(useful, 0.0) / (RHO_CP * max(T_CAP - tz, 0.5)), f_floor)
                        m["flow_rh"] += f
                        m["flow_rh_min"] += min(f_min, f)
        if term or trunc:
            steps = k + 1
            break

    # ---- CUSUM / windowed innovation feasibility ----
    E, OCC, NOW, CNT, DAYKEY = E[:steps], OCC[:steps], NOW[:steps], CNT[:steps], DAYKEY[:steps]
    cs = np.cumsum(E, axis=0)
    W6 = cs - np.vstack([np.zeros((6, nz)), cs[:-6]])
    W12 = cs - np.vstack([np.zeros((12, nz)), cs[:-12]])
    CUS = np.zeros_like(E)
    for d in np.unique(DAYKEY):
        idx = np.where(DAYKEY == d)[0]
        CUS[idx] = np.cumsum(E[idx], axis=0)

    feats = {"win6": W6, "win12": W12, "cusum_day": CUS}
    cusum_res = {}
    for name, F in feats.items():
        best = None
        for lag in range(0, 4):
            ks = np.arange(12 + lag, steps)
            mask_t = NOW[ks] & (CNT[ks] > 0)
            ks = ks[mask_t]
            f = F[ks].ravel()
            o = OCC[ks - lag].ravel()
            ok = o >= 0
            st = _class_stats(f[ok], o[ok])
            score = st["snr01"] if np.isfinite(st["snr01"]) else -9
            if best is None or score > best[0]:
                best = (score, lag, st)
        cusum_res[name] = {"lag": best[1], **{str(kk): vv for kk, vv in best[2].items()}}

    # Change detection: windowed innovation vs change in O_z over same window
    lag = cusum_res["win6"]["lag"]
    ks = np.arange(18 + lag, steps)
    ks = ks[NOW[ks]]
    dO = (OCC[ks - lag] - OCC[ks - lag - 6]).ravel().astype(float)
    w6 = W6[ks].ravel()
    ok = (OCC[ks - lag].ravel() >= 0) & (OCC[ks - lag - 6].ravel() >= 0)
    corr_change = float(np.corrcoef(w6[ok], dO[ok])[0, 1]) if ok.sum() > 10 else float("nan")

    return {
        "scenario": f"{building}/{weather}", "nz": nz, "na": pol.na, "steps": steps,
        "elapsed_s": time.time() - t0, "m": m, "cusum": cusum_res, "corr_w6_dO": corr_change,
        "guarded": int(pol.stats.get("guarded_steps", 0)),
        "n_cont": int(meta["n_continuous_action"]), "n_disc": int(meta["n_discrete_action"]),
        "act_norm": {k: (v.get("min_native_value"), v.get("max_native_value"))
                     for k, v in (meta.get("action_normalization_metadata") or {}).items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=864)
    args = ap.parse_args()
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(SCENARIOS)) as pool:
        res = list(pool.map(_audit, [(b, w, args.steps) for b, w in SCENARIOS]))

    r0 = res[0]
    print("\n=== ACTION SPEC (from meta, building_train_1) ===")
    print(f"n_continuous={r0['n_cont']}  n_discrete={r0['n_disc']} (na={r0['na']})")
    seen = {}
    for k, v in r0["act_norm"].items():
        key = re.sub(r"^(ahu_\d+_|VAV_\d+_|.*?_VAV_\d+_)", "", k)
        seen.setdefault(key, v)
    for k, v in sorted(seen.items()):
        print(f"  {k:48s} native [{v[0]}, {v[1]}]")

    print("\n=== 1. VENTILATION TAX & EXCESS AIRFLOW WHILE HEATING ===")
    for r in res:
        m = r["m"]
        tdis = m["tdis_wsum"] / max(m["tdis_w"], 1e-9)
        print(f"[{r['scenario']}] gas_steps={m['gas_steps']} | Gas={m['gas_kwh']:.0f} kWh | "
              f"Coil={m['coil_kwh']:.0f} kWh | UsefulToZones={m['useful_kwh']:.0f} kWh | "
              f"VentTax(30%OA)={m['vent_tax_kwh']:.0f} kWh ({100*m['vent_tax_kwh']/max(m['gas_kwh'],1e-9):.1f}% of gas) | "
              f"T_dis(flow-wtd)={tdis:.2f} K (cap 308.15, gap {T_CAP-tdis:.2f} K) | "
              f"near-cap={100*m['rh_near_cap']/max(m['rh_vav_steps'],1):.1f}% | "
              f"flow/minflow={m['flow_rh']/max(m['flow_rh_min'],1e-9):.2f}x")

    print("\n=== 2. DAMPER FLOOR (0.10) WASTE ===")
    for r in res:
        m = r["m"]
        print(f"[{r['scenario']}] floor&no-need zone-steps={100*m['floor_noneed_zone_steps']/max(m['on_zone_steps'],1):.1f}% "
              f"of AHU-ON zone-steps | share of AHU airflow={100*m['flow_floor_noneed']/max(m['flow_total'],1e-9):.1f}% | "
              f"fan kWh={m['fan_floor_noneed_kwh']:.1f}/{m['fan_kwh']:.1f} | vent-tax kWh={m['vent_floor_noneed_kwh']:.1f}")

    print("\n=== 3. DUTY-CYCLING (AHU PWM) HEADROOM ===")
    for r in res:
        m = r["m"]
        on = max(m["ahu_on"], 1)
        print(f"[{r['scenario']}] AHU-ON steps={m['ahu_on']} (comfort {m['ahu_on_comfort']}, off-hours {m['ahu_on_off_hours']}) | "
              f"load<35%={100*m['ahu_low']/on:.1f}% | P<=205Pa={100*m['ahu_pfloor']/on:.1f}% | "
              f"all-dampers-floor={100*m['ahu_allfloor']/on:.1f}% | PWM-candidate={100*m['ahu_pwm']/on:.1f}% "
              f"(fan {m['fan_kwh_pwm']:.1f}/{m['fan_kwh']:.1f} kWh)")

    print("\n=== 4. WINDOWED INNOVATION / CUSUM vs O_z (W, comfort hours, building occupied) ===")
    for r in res:
        print(f"[{r['scenario']}] corr(win6, dO_z over window)={r['corr_w6_dO']:.3f}")
        for name, c in r["cusum"].items():
            s0, s1, s2 = c["0"], c["1"], c["2"]
            print(f"   {name:9s} lag={c['lag']} | O=0: {s0[0]:7.1f}+-{s0[1]:6.1f} (n={s0[2]}) | "
                  f"O=1: {s1[0]:7.1f}+-{s1[1]:6.1f} (n={s1[2]}) | O=2: {s2[0]:7.1f}+-{s2[1]:6.1f} (n={s2[2]}) | "
                  f"SNR01={c['snr01']:.2f} acc01={c['acc01']:.2f} | SNR12={c['snr12']:.2f} acc12={c['acc12']:.2f}")

    for r in res:
        print(f"runtime [{r['scenario']}]: {r['elapsed_s']:.1f}s, guarded={r['guarded']}")
    out = PROJECT_ROOT / "audit_v2_headroom.json"
    out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out} (wall {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
