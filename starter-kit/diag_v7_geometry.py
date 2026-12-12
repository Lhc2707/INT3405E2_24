#!/usr/bin/env python3
"""Fast exact-lag diagnostic of 70 W occupancy signal & zone_map wall deconvolution."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from my_policy_v4 import BreakthroughV4Policy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment


def extract_zone_graph(zone_map: np.ndarray, zones: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = np.asarray(zone_map)
    rows, cols = grid.shape
    nz = len(zones)
    cv_m = 0.20

    interior = grid == 0
    label = np.zeros((rows, cols), dtype=np.int32)
    sizes: list[int] = []
    for start in np.flatnonzero(interior.ravel()):
        r0, c0 = divmod(int(start), cols)
        if label[r0, c0]:
            continue
        tag = len(sizes) + 1
        label[r0, c0] = tag
        stack = [(r0, c0)]
        cnt = 0
        while stack:
            r, c = stack.pop()
            cnt += 1
            if r > 0 and interior[r - 1, c] and not label[r - 1, c]:
                label[r - 1, c] = tag
                stack.append((r - 1, c))
            if r + 1 < rows and interior[r + 1, c] and not label[r + 1, c]:
                label[r + 1, c] = tag
                stack.append((r + 1, c))
            if c > 0 and interior[r, c - 1] and not label[r, c - 1]:
                label[r, c - 1] = tag
                stack.append((r, c - 1))
            if c + 1 < cols and interior[r, c + 1] and not label[r, c + 1]:
                label[r, c + 1] = tag
                stack.append((r, c + 1))
        sizes.append(cnt)

    tag_to_zone = np.full(len(sizes) + 1, -1, dtype=np.int32)
    areas = np.full(nz, 120.0, dtype=np.float64)
    for zi, zname in enumerate(zones):
        m = re.search(r"(\d+)$", zname)
        num = int(m.group(1)) - 1 if m else zi
        if 0 <= num < len(sizes):
            tag_to_zone[num + 1] = zi
            areas[zi] = max(4.0, (cv_m ** 2) * sizes[num])

    zgrid = np.where(label > 0, tag_to_zone[label], -1)
    l_int = np.zeros((nz, nz), dtype=np.float64)
    l_ext = np.zeros(nz, dtype=np.float64)
    wall_mask = zgrid == -1

    up, dn, mid_h = zgrid[:-2, :], zgrid[2:, :], wall_mask[1:-1, :]
    shared_h = mid_h & (up >= 0) & (dn >= 0) & (up != dn)
    if np.any(shared_h):
        np.add.at(l_int, (up[shared_h], dn[shared_h]), cv_m)
        np.add.at(l_int, (dn[shared_h], up[shared_h]), cv_m)

    lt, rt, mid_v = zgrid[:, :-2], zgrid[:, 2:], wall_mask[:, 1:-1]
    shared_v = mid_v & (lt >= 0) & (rt >= 0) & (lt != rt)
    if np.any(shared_v):
        np.add.at(l_int, (lt[shared_v], rt[shared_v]), cv_m)
        np.add.at(l_int, (rt[shared_v], lt[shared_v]), cv_m)

    r_idx, c_idx = np.nonzero(zgrid >= 0)
    z_vals = zgrid[r_idx, c_idx]
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        r1, c1 = r_idx + dr, c_idx + dc
        in1 = (r1 >= 0) & (r1 < rows) & (c1 >= 0) & (c1 < cols)
        w1 = np.ones(r_idx.size, dtype=bool)
        w1[in1] = zgrid[r1[in1], c1[in1]] == -1
        r2, c2 = r_idx + 2 * dr, c_idx + 2 * dc
        in2 = (r2 >= 0) & (r2 < rows) & (c2 >= 0) & (c2 < cols)
        w2 = np.ones(r_idx.size, dtype=bool)
        w2[in2] = zgrid[r2[in2], c2[in2]] == -1
        ext_face = w1 & w2
        if np.any(ext_face):
            np.add.at(l_ext, z_vals[ext_face], cv_m)

    return areas, l_ext, l_int


def run_lag_check(scenario: str, steps: int = 1440) -> None:
    sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / scenario
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 0.0
    meta = create_building_meta_data(env, sc_dir)
    pol = BreakthroughV4Policy(meta, env.action_spec(), enable_gen_fix=True, enable_pump_boiler_u=True, enable_precool=True, enable_occ_gating=False)
    areas, l_ext, l_int = extract_zone_graph(np.asarray(meta["zone_map"]), pol.zones)

    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res
    occ_fn = env.building.occupancy
    sim = env.building.simulator
    dt = pd.Timedelta(sim.time_step_sec, unit="s")
    room_ids = [z.replace("VAV_", "room_") for z in pol.zones]

    occ_hist: list[np.ndarray] = []
    temp_hist: list[np.ndarray] = []
    tout_hist: list[float] = []

    # Check lags 1, 2, 3 to find exact alignment!
    lag_hits = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    lag_snr = {1: [], 2: [], 3: []}
    dep_by_moved = {1: [0, 0], 2: [0, 0], 3: [0, 0]}  # [total, top-k exact match]
    arr_by_moved = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
    v4_dep_cred_true = 0
    v4_dep_cred_total = 0

    g_int_mat = 7.5 * l_int
    g_int_row = np.sum(g_int_mat, axis=1)
    g_ext_vec = 4.35 * l_ext
    graph_hits_lag2 = [0, 0]
    graph_snr_lag2 = []

    for step in range(steps):
        ts = sim.current_timestamp
        true_occ = np.array([float(occ_fn.average_zone_occupancy(rid, ts, ts + dt)) for rid in room_ids], dtype=np.float64)
        prev_dep_cred = pol.departed_credit.copy()
        action = pol.get_action(obs)

        # Check newly credited departures by V4!
        new_cred = pol.departed_credit - prev_dep_cred
        if np.any(new_cred > 0) and len(occ_hist) >= 2:
            # Compare against actual departures over recent 2 steps
            d_o2 = occ_hist[-2] - occ_hist[-1] if len(occ_hist) >= 2 else np.zeros(pol.nz)
            for z in np.flatnonzero(new_cred > 0):
                v4_dep_cred_total += int(new_cred[z])
                if d_o2[z] > 0.5 or (len(occ_hist) >= 3 and (occ_hist[-3][z] - occ_hist[-2][z]) > 0.5):
                    v4_dep_cred_true += int(new_cred[z])

        reading_t = pol.seen.copy()
        tout_t = float(pol._kelvin(obs[pol.outside_col[0]], "outside_air_temperature_sensor", 290.0)) if pol.outside_col and pol.outside_col[0] is not None else 290.0

        if len(occ_hist) >= 4 and pol.innovation is not None and pol.sensitivity is not None and not pol.mode_changed:
            for lag in (1, 2, 3):
                # occ_hist[-lag] vs occ_hist[-lag-1]
                d_occ = occ_hist[-lag] - occ_hist[-lag - 1]
                moved = int(round(abs(float(np.sum(d_occ)))))
                if moved == 1 and float(np.sum(d_occ)) < 0:
                    true_z = int(np.argmax(np.abs(d_occ)))
                    raw_v4 = -pol.innovation / (70.0 * pol.sensitivity)
                    surp_v4 = raw_v4 - np.median(raw_v4)
                    for grp in pol.members:
                        if grp.size >= 4:
                            surp_v4[grp] = raw_v4[grp] - np.median(raw_v4[grp])
                    mad_v4 = max(1e-3, 1.4826 * float(np.median(np.abs(surp_v4))))
                    lag_hits[lag][1] += 1
                    lag_snr[lag].append(float(surp_v4[true_z]) / mad_v4)
                    if int(np.argmax(surp_v4)) == true_z:
                        lag_hits[lag][0] += 1

                    if lag == 2 and len(temp_hist) >= 3:
                        dt_room = temp_hist[-1] - temp_hist[-2]
                        dt_out = tout_hist[-1] - tout_hist[-2]
                        dq_int = g_int_mat @ dt_room - g_int_row * dt_room
                        dq_ext = g_ext_vec * (dt_out - dt_room)
                        q_g = pol.innovation / pol.sensitivity - (dq_int + dq_ext)
                        raw_g = -q_g / 70.0
                        surp_g = raw_g - np.median(raw_g)
                        for grp in pol.members:
                            if grp.size >= 4:
                                surp_g[grp] = raw_g[grp] - np.median(raw_g[grp])
                        mad_g = max(1e-3, 1.4826 * float(np.median(np.abs(surp_g))))
                        graph_hits_lag2[1] += 1
                        graph_snr_lag2.append(float(surp_g[true_z]) / mad_g)
                        if int(np.argmax(surp_g)) == true_z:
                            graph_hits_lag2[0] += 1

            # Also check moved = 1, 2, 3+ at lag=2 for both arrivals and departures!
            d2 = occ_hist[-2] - occ_hist[-3]
            m2 = int(round(abs(float(np.sum(d2)))))
            if m2 >= 1:
                bucket = min(3, m2)
                sign = 1.0 if float(np.sum(d2)) > 0 else -1.0
                raw_v4 = sign * pol.innovation / (70.0 * pol.sensitivity)
                surp_v4 = raw_v4 - np.median(raw_v4)
                for grp in pol.members:
                    if grp.size >= 4:
                        surp_v4[grp] = raw_v4[grp] - np.median(raw_v4[grp])
                true_set = set(np.flatnonzero(np.abs(d2) > 0.5).tolist())
                top_k = set(np.argsort(surp_v4)[-len(true_set):].tolist())
                if sign < 0:
                    dep_by_moved[bucket][0] += 1
                    if top_k == true_set:
                        dep_by_moved[bucket][1] += 1
                else:
                    arr_by_moved[bucket][0] += 1
                    if top_k == true_set:
                        arr_by_moved[bucket][1] += 1

        occ_hist.append(true_occ.copy())
        temp_hist.append(reading_t.copy())
        tout_hist.append(tout_t)
        if len(occ_hist) > 6:
            del occ_hist[0]
            del temp_hist[0]
            del tout_hist[0]

        step_out = env.step(action)
        obs = step_out[0]
        if (step_out[2] or step_out[3]) if len(step_out) == 5 else step_out[2]:
            break

    print("=" * 96)
    print(f"SCENARIO: {scenario}")
    for lag in (1, 2, 3):
        h, tot = lag_hits[lag]
        med = float(np.median(lag_snr[lag])) if lag_snr[lag] else 0.0
        print(f"  Lag={lag} (1p dep): Top-1 = {h}/{tot} ({100.0*h/max(1,tot):5.1f}%) | Median SNR = {med:6.2f}")
    gh, gtot = graph_hits_lag2
    gmed = float(np.median(graph_snr_lag2)) if graph_snr_lag2 else 0.0
    print(f"  Graph-Deconv Lag=2: Top-1 = {gh}/{gtot} ({100.0*gh/max(1,gtot):5.1f}%) | Median SNR = {gmed:6.2f}")
    print(f"  V4 Departed-Credit Precision: {v4_dep_cred_true}/{v4_dep_cred_total} ({100.0*v4_dep_cred_true/max(1,v4_dep_cred_total):5.1f}%)")
    print(f"  Dep exact top-k by moved (lag=2): 1p={dep_by_moved[1][1]}/{dep_by_moved[1][0]} | 2p={dep_by_moved[2][1]}/{dep_by_moved[2][0]} | 3+p={dep_by_moved[3][1]}/{dep_by_moved[3][0]}")
    print(f"  Arr exact top-k by moved (lag=2): 1p={arr_by_moved[1][1]}/{arr_by_moved[1][0]} | 2p={arr_by_moved[2][1]}/{arr_by_moved[2][0]} | 3+p={arr_by_moved[3][1]}/{arr_by_moved[3][0]}")


if __name__ == "__main__":
    for sc in ("building_train_8/phoenix_4", "building_train_1/fairbanks_1"):
        run_lag_check(sc, steps=1440)
