#!/usr/bin/env python3
"""Smoke, Latency, C=125, and Missing-Meta Stress Test for BreakthroughV7Policy (`test_v7_smoke.py`)."""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import copy
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from my_policy_v4 import BreakthroughV4Policy
from my_policy_v7 import BreakthroughV7Policy
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment


def main() -> int:
    # 1. 85-zone single-process latency & action validity on denver_8
    sc_dir = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_2" / "denver_8"
    env = load_hybrid_environment(sc_dir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 0.0
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()

    pol_v4 = BreakthroughV4Policy(meta, spec, enable_gen_fix=True, enable_pump_boiler_u=True, enable_precool=True, enable_occ_gating=False)
    pol_v7 = BreakthroughV7Policy(meta, spec)  # default = V7_GRAPH_EXACT

    for name, pol in (("V4_CORE", pol_v4), ("V7_GRAPH_EXACT", pol_v7)):
        res = env.reset()
        obs = res[0] if isinstance(res, tuple) else res
        pol.reset()
        t_act = 0.0
        n_steps = 288
        for _ in range(n_steps):
            t0 = time.perf_counter()
            act = pol.get_action(obs)
            t_act += time.perf_counter() - t0
            assert np.all(np.isfinite(act["continuous_action"]))
            assert float(np.min(act["continuous_action"])) >= -1.0001
            assert float(np.max(act["continuous_action"])) <= 1.0001
            out = env.step(act)
            obs = out[0]
        ms = 1000.0 * t_act / n_steps
        print(f"[LATENCY 85z denver_8] {name:16s}: {ms:.3f} ms/step | guarded={pol.stats['guarded_steps']}")
        assert ms < 2.0, f"Latency {ms:.3f} ms/step exceeded 2.0 ms!"
        assert pol.stats["guarded_steps"] == 0

    # 2. Missing optional meta keys stress test (delete zone_map, holidays, eco_temp_window, act_norm, obs_norm)
    stripped_meta = copy.deepcopy(meta)
    for k in ("zone_map", "holidays", "eco_temp_window", "action_normalization_metadata", "observation_normalization_metadata"):
        stripped_meta.pop(k, None)
    pol_strip = BreakthroughV7Policy(stripped_meta, spec)
    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res
    for _ in range(96):
        act = pol_strip.get_action(obs)
        assert np.all(np.isfinite(act["continuous_action"]))
        obs = env.step(act)[0]
    assert pol_strip.stats["guarded_steps"] == 0
    print(f"[STRESS STRIPPED META] PASS | guarded={pol_strip.stats['guarded_steps']}")

    # 3. C = 125.0 occupancy normalization test on singapore_4 (288 steps)
    sc_sg = PROJECT_ROOT / "smart_buildings" / "training_scenarios" / "building_train_5" / "singapore_4"
    env_sg = load_hybrid_environment(sc_sg / "config.gin")
    env_sg.metrics_path = None
    env_sg._occupancy_normalization_constant = 125.0
    meta_sg = create_building_meta_data(env_sg, sc_sg)
    pol_sg = BreakthroughV7Policy(meta_sg, env_sg.action_spec())
    res = env_sg.reset()
    obs = res[0] if isinstance(res, tuple) else res
    for _ in range(288):
        act = pol_sg.get_action(obs)
        assert np.all(np.isfinite(act["continuous_action"]))
        obs = env_sg.step(act)[0]
    assert pol_sg.stats["guarded_steps"] == 0
    assert pol_sg.occ_norm_locked and abs(pol_sg.occ_norm_c - 125.0) < 1e-3
    print(f"[C=125.0 singapore_4]  PASS | occ_norm_c={pol_sg.occ_norm_c} | guarded={pol_sg.stats['guarded_steps']}")
    print("ALL V7 SMOKE, LATENCY & STRESS TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
