#!/usr/bin/env python3
"""Stage 4.1 Verification Suite: Unit-Tests, Latency & `--gaming-mode` Resource Audit (`test_v5_suite.py`)."""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import copy
import json
import sys
import time
from pathlib import Path

if __name__ != "__mp_main__":
    import numpy as np
    import psutil
    import torch

    torch.set_num_threads(1)

    PROJECT_ROOT = Path(__file__).resolve().parent
    os.chdir(PROJECT_ROOT)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from my_policy_v4 import BreakthroughV4Policy  # noqa: E402
    from my_policy_v5 import (  # noqa: E402
        GLOBAL_ACT_DIM,
        PER_AHU_ACT_DIM,
        HybridV5Policy,
        create_zero_init_actor_weights,
        decode_weights_from_b64,
        encode_weights_to_b64,
    )
    from smart_buildings.evaluate import (  # noqa: E402
        DEFAULT_SCENARIOS_DIR,
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )
    from train_v5_ppo import V5ActorCritic, _pad_obs_batch, measure_tree_ram_mb  # noqa: E402
    from v5_data_pool import V5DataPool  # noqa: E402
    from v5_rl_env import (  # noqa: E402
        V5SubprocVecEnv,
        apply_process_resource_limits,
        compute_gaming_affinity_cpus,
    )


def _make_nonzero_test_weights(seed: int = 123) -> dict[str, np.ndarray]:
    w = create_zero_init_actor_weights(seed=seed)
    rng = np.random.default_rng(seed)
    w["ahu_head_w"] = (0.08 * rng.standard_normal(w["ahu_head_w"].shape)).astype(np.float32)
    w["ahu_head_b"] = (0.05 * rng.standard_normal(w["ahu_head_b"].shape)).astype(np.float32)
    w["glob_head_w"] = (0.08 * rng.standard_normal(w["glob_head_w"].shape)).astype(np.float32)
    w["glob_head_b"] = (0.05 * rng.standard_normal(w["glob_head_b"].shape)).astype(np.float32)
    return w


def test_1_zero_init_and_torch_numpy_parity() -> dict:
    print("\n[TEST 1] Zero-Init Parity vs V4-Core (< 1e-9) & Torch/NumPy Equivalence...")
    max_diffs: dict[str, float] = {}

    for bldg, weath, c_norm in [
        ("building_train_2", "denver_8", 0.0),
        ("building_train_5", "singapore_4", 125.0),
    ]:
        sdir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / bldg / weath
        env = load_hybrid_environment(sdir / "config.gin")
        env.metrics_path = None
        env.occupancy_normalization_constant = c_norm
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, sdir)
        spec = env.action_spec()

        pol_v4 = BreakthroughV4Policy(
            meta, spec,
            enable_gen_fix=True,
            enable_pump_boiler_u=True,
            enable_precool=True,
            enable_occ_gating=False,
        )
        pol_v5 = HybridV5Policy(meta, spec)

        obs, _ = env.reset()
        max_cont_diff = 0.0
        max_disc_diff = 0
        for _ in range(72):
            a4 = pol_v4.get_action(obs)
            a5 = pol_v5.get_action(obs)
            c_diff = float(np.max(np.abs(a4["continuous_action"] - a5["continuous_action"])))
            d_diff = int(np.max(np.abs(a4["discrete_action"] - a5["discrete_action"])))
            max_cont_diff = max(max_cont_diff, c_diff)
            max_disc_diff = max(max_disc_diff, d_diff)
            obs, _, _, _, _ = env.step(validate_action(a5, spec))

        key = f"{bldg}/{weath}(C={c_norm})"
        max_diffs[key] = max_cont_diff
        print(f"  {key:38s}: max_cont_diff = {max_cont_diff:.3e}, max_disc_diff = {max_disc_diff}, guarded = {pol_v5.stats['guarded_steps']}")
        assert max_cont_diff < 1e-9 and max_disc_diff == 0, f"Zero-init parity failed on {key}!"
        assert pol_v5.stats["guarded_steps"] == 0

    # Also verify non-zero PyTorch Actor vs Pure-NumPy Actor & Base64 roundtrip
    nz_w = _make_nonzero_test_weights(99)
    b64 = encode_weights_to_b64(nz_w)
    decoded = decode_weights_from_b64(b64)
    model = V5ActorCritic()
    model.load_from_numpy_actor_weights(decoded)

    pol_v5.load_actor_weights_dict(decoded)
    g_obs = pol_v5._last_global_obs
    a_obs = pol_v5._last_ahu_obs
    u_ahu_np, u_glob_np = pol_v5.forward_actor_numpy(g_obs, a_obs)

    with torch.no_grad():
        gt = torch.from_numpy(g_obs).unsqueeze(0)
        at = torch.from_numpy(a_obs).unsqueeze(0)
        mt = torch.ones((1, a_obs.shape[0]), dtype=torch.bool)
        mu_a_t, mu_g_t = model.forward_actor(gt, at, mt)
        u_ahu_th = torch.tanh(mu_a_t).squeeze(0).numpy()
        u_glob_th = torch.tanh(mu_g_t).squeeze(0).numpy()

    th_np_diff = max(
        float(np.max(np.abs(u_ahu_np - u_ahu_th))),
        float(np.max(np.abs(u_glob_np - u_glob_th))),
    )
    print(f"  PyTorch vs Pure-NumPy non-zero forward max_diff = {th_np_diff:.3e} (b64 len={len(b64):,} chars)")
    assert th_np_diff < 1e-5
    del env, pol_v4, pol_v5, model
    import gc
    gc.collect()
    return {"zero_init_max_diffs": max_diffs, "torch_numpy_diff": th_np_diff, "b64_bytes": len(b64)}


def test_2_latency_and_extreme_stress() -> dict:
    print("\n[TEST 2] 85-Zone Pure-NumPy Latency (< 2 ms/step) & Extreme +-1.0 / Stripped-Meta Stress...")
    sdir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / "building_train_2" / "denver_8"
    env = load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    meta = create_building_meta_data(env, sdir)
    spec = env.action_spec()
    obs0, _ = env.reset()

    # Measure with NON-ZERO weights so all residual modulation branches execute!
    nz_w = _make_nonzero_test_weights(777)
    pol = HybridV5Policy(meta, spec, weights_dict=nz_w)
    for _ in range(8):
        pol.get_action(obs0)
    pol.reset()

    n_bench = 288
    t0 = time.perf_counter()
    for k in range(n_bench):
        obs_step = obs0.copy()
        if "hod_sin_000" in pol.col and "hod_cos_000" in pol.col:
            ang = 2.0 * np.pi * ((6.0 + k / 12.0) % 24.0) / 24.0
            obs_step[pol.col["hod_sin_000"]] = np.sin(ang)
            obs_step[pol.col["hod_cos_000"]] = np.cos(ang)
        pol.get_action(obs_step)
    ms_per_step = 1000.0 * (time.perf_counter() - t0) / n_bench
    print(f"  85-Zone `denver_8` active-RL pure-NumPy latency = {ms_per_step:.3f} ms/step (limit < 2.000 ms/step)")
    assert ms_per_step < 2.0, f"Latency {ms_per_step:.3f} ms exceeded 2.0 ms!"
    assert pol.stats["guarded_steps"] == 0

    # Extreme +-1.0 RL action boundary stress test on live simulator
    pol.reset()
    obs, _ = env.reset()
    rng = np.random.default_rng(2026)
    extremes = [
        (np.ones((pol.na, PER_AHU_ACT_DIM)), np.ones(GLOBAL_ACT_DIM)),
        (-np.ones((pol.na, PER_AHU_ACT_DIM)), -np.ones(GLOBAL_ACT_DIM)),
        (np.array([[1.0, -1.0, 1.0, -1.0]] * pol.na), np.array([1.0, -1.0, 1.0])),
        (np.array([[-1.0, 1.0, -1.0, 1.0]] * pol.na), np.array([-1.0, 1.0, -1.0])),
    ]
    for step_i in range(36):
        pol.prepare_rl_step(obs)
        if step_i < len(extremes) * 4:
            ua, ug = extremes[step_i % len(extremes)]
        else:
            ua = rng.choice([-1.0, 1.0], size=(pol.na, PER_AHU_ACT_DIM))
            ug = rng.choice([-1.0, 1.0], size=(GLOBAL_ACT_DIM,))
        raw_act = pol.finish_rl_step(ua, ug)
        valid_act = validate_action(raw_act, spec)
        obs, _, _, _, _ = env.step(valid_act)
    print(f"  Extreme +-1.0 boundary 36-step live rollout: guarded_steps = {pol.stats['guarded_steps']}")
    assert pol.stats["guarded_steps"] == 0

    # Stripped optional metadata keys stress test
    minimal_meta = copy.deepcopy(meta)
    for opt_key in [
        "holidays",
        "eco_temp_window",
        "zone_map",
        "floor_plan",
        "num_floors",
        "time_zone",
        "observation_normalization_metadata",
        "action_normalization_metadata",
        "morning_start_hour",
        "evening_start_hour",
    ]:
        minimal_meta.pop(opt_key, None)
    minimal_meta["aha_zone_assignments"] = minimal_meta.pop("ahu_zone_assignments")

    pol_min = HybridV5Policy(minimal_meta, None, weights_dict=nz_w)
    for _ in range(16):
        act_min = pol_min.get_action(obs)
        validate_action(act_min, spec)
    print(f"  Stripped minimal `meta` + `action_spec=None` stress test: guarded_steps = {pol_min.stats['guarded_steps']}")
    assert pol_min.stats["guarded_steps"] == 0
    del env, pol, pol_min
    import gc
    gc.collect()

    return {"denver_8_ms_per_step": round(ms_per_step, 4), "guarded_steps": 0}


def test_3_gaming_mode_ram_cpu_gpu_audit() -> dict:
    print("\n[TEST 3] Live `--gaming-mode` 3-Worker Resource Audit (RAM < 2.8 GB, IDLE Priority, Affinity, 0% GPU)...")
    main_res = apply_process_resource_limits(gaming_mode=True)
    expected_aff = compute_gaming_affinity_cpus()

    pool = V5DataPool(pool_mode="ood", procedural_count=28)
    model = V5ActorCritic().to(torch.device("cpu"))
    rng = np.random.default_rng(7)

    vec_env = V5SubprocVecEnv(num_envs=3, gaming_mode=True, ema_alpha=0.35)
    peak_total_mb = 0.0
    worker_pids: list[int] = []

    try:
        w_infos = vec_env.ping_workers_info()
        worker_pids = [int(w["pid"]) for w in w_infos]

        print(f"  Main   PID={main_res['pid']:6d} | Prio={main_res['priority_name']} ({main_res['priority_hex']}) | Affinity={main_res['cpu_affinity']}")
        assert main_res["priority_name"] == "IDLE_PRIORITY_CLASS", f"Expected IDLE_PRIORITY_CLASS, got {main_res}"
        assert main_res["cpu_affinity"] == expected_aff, f"Expected affinity {expected_aff}, got {main_res['cpu_affinity']}"

        for w in w_infos:
            print(
                f"  Worker PID={w['pid']:6d} | Prio={w['priority_name']} ({w['priority_hex']}) | "
                f"Affinity={w['cpu_affinity']} | TorchImported={w['torch_imported']}"
            )
            assert w["priority_name"] == "IDLE_PRIORITY_CLASS"
            assert w["cpu_affinity"] == expected_aff
            assert w["torch_imported"] is False

        # Deliberately pick the 3 HEAVIEST buildings in the entire 50-scenario OOD pool (e.g. 110..135 zones!)
        heavy_top3 = sorted(pool.train_scenarios, key=lambda s: s.est_zones, reverse=True)[:3]
        specs_round1 = [
            pool.sample_rollout_spec(rng).__class__(
                scenario=sc,
                start_offset_steps=0,
                episode_steps=1440,
                seed_offset=11,
                occ_norm=0.0,
            )
            for sc in heavy_top3
        ]
        cur_obs = vec_env.reset_all(specs_round1)

        for _ in range(12):
            gt, at, _pgt, _pat, mt = _pad_obs_batch(cur_obs, torch.device("cpu"))
            with torch.no_grad():
                mu_a, mu_g = model.forward_actor(gt, at, mt)
            ua_np = np.tanh(mu_a.numpy())
            ug_np = np.tanh(mu_g.numpy())
            acts = [(ua_np[i, : int(cur_obs[i]["num_ahus"])], ug_np[i]) for i in range(3)]
            res = vec_env.step_all(acts)
            cur_obs = [r[0] for r in res]

        tot_mb_1, main_mb_1, w_mb_1 = measure_tree_ram_mb(worker_pids)
        peak_total_mb = max(peak_total_mb, tot_mb_1)
        print(
            f"  [Heavy 3 Buildings {[s.est_zones for s in heavy_top3]} zones] "
            f"Total RSS = {tot_mb_1:.1f} MB ({tot_mb_1/1024.0:.3f} GB) | Main={main_mb_1:.1f} MB | Workers={[round(x,1) for x in w_mb_1]} MB"
        )

        # Swap all 3 workers to 3 DIFFERENT buildings to verify `del env` + `gc.collect()` prevents RAM growth!
        next3 = sorted(pool.train_scenarios, key=lambda s: s.est_zones, reverse=True)[3:6]
        specs_round2 = [
            specs_round1[0].__class__(
                scenario=sc,
                start_offset_steps=288,
                episode_steps=1440,
                seed_offset=22,
                occ_norm=125.0,
            )
            for sc in next3
        ]
        cur_obs = vec_env.reset_all(specs_round2)
        for _ in range(8):
            acts = [(np.zeros((int(cur_obs[i]["num_ahus"]), 4)), np.zeros(3)) for i in range(3)]
            res = vec_env.step_all(acts)
            cur_obs = [r[0] for r in res]

        tot_mb_2, main_mb_2, w_mb_2 = measure_tree_ram_mb(worker_pids)
        peak_total_mb = max(peak_total_mb, tot_mb_2)
        print(
            f"  [After Building Swap {[s.est_zones for s in next3]} zones] "
            f"Total RSS = {tot_mb_2:.1f} MB ({tot_mb_2/1024.0:.3f} GB) | Main={main_mb_2:.1f} MB | Workers={[round(x,1) for x in w_mb_2]} MB"
        )

        assert peak_total_mb < 2867.2, f"Total RAM {peak_total_mb:.1f} MB exceeded 2.8 GB (2867.2 MB)!"
        assert not torch.cuda.is_available(), "Expected CPU-only torch (0% GPU)!"
    finally:
        vec_env.close()

    time.sleep(0.3)
    surviving = [pid for pid in worker_pids if psutil.pid_exists(pid)]
    print(f"  Post-close surviving worker PIDs: {surviving} (expected [])")
    assert len(surviving) == 0, f"Orphaned worker processes remained alive: {surviving}"

    return {
        "peak_total_ram_mb": round(peak_total_mb, 1),
        "peak_total_ram_gb": round(peak_total_mb / 1024.0, 3),
        "main_priority": main_res["priority_name"],
        "cpu_affinity": main_res["cpu_affinity"],
        "gpu_used_pct": 0,
        "surviving_workers": len(surviving),
    }


def _eval_continuity_case(job: tuple[str, str, str, float, int]) -> dict:
    """Worker function for 2880-step Zero-Init Continuity Smoke Test."""
    import numpy as np
    from pathlib import Path

    p_root = Path(__file__).resolve().parent
    os.chdir(p_root)
    if str(p_root) not in sys.path:
        sys.path.insert(0, str(p_root))

    from my_policy_v4 import BreakthroughV4Policy
    from my_policy_v5 import HybridV5Policy, create_zero_init_actor_weights
    from smart_buildings.evaluate import (
        DEFAULT_SCENARIOS_DIR,
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    bldg, weath, tag, u_const, num_steps = job
    sdir = p_root / DEFAULT_SCENARIOS_DIR / bldg / weath
    env = load_hybrid_environment(sdir / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = create_building_meta_data(env, sdir)
    spec = env.action_spec()

    if tag == "v4_core":
        pol = BreakthroughV4Policy(
            meta, spec,
            enable_gen_fix=True,
            enable_pump_boiler_u=True,
            enable_precool=True,
            enable_occ_gating=False,
        )
    else:
        w = create_zero_init_actor_weights(seed=42)
        if abs(u_const) > 0.0:
            raw_bias = float(np.arctanh(np.clip(u_const, -0.999999, 0.999999)))
            w["ahu_head_b"] = np.full(w["ahu_head_b"].shape, raw_bias, dtype=np.float32)
            w["glob_head_b"] = np.full(w["glob_head_b"].shape, raw_bias, dtype=np.float32)
        pol = HybridV5Policy(meta, spec, weights_dict=w, enable_residual_rl=True)

    obs, _ = env.reset()
    tot_reward = 0.0
    steps_run = 0
    for _ in range(int(num_steps)):
        raw_act = pol.get_action(obs)
        act = validate_action(raw_act, spec)
        obs, r, term, trunc, _ = env.step(act)
        tot_reward += float(r)
        steps_run += 1
        if term or trunc:
            break

    return {
        "scenario": f"{bldg}/{weath}",
        "tag": tag,
        "u_const": u_const,
        "steps": steps_run,
        "kaggle_per_step": (-tot_reward) / max(1, steps_run),
        "guarded_steps": int(pol.stats.get("guarded_steps", 0)),
        "rl_active_steps": int(pol.stats.get("v5_rl_active_steps", 0)),
    }


def test_4_zero_init_continuity_2880(num_steps: int = 2880) -> dict:
    import concurrent.futures

    print(f"\n[TEST 4] Zero-Init Continuity Smoke Test ({num_steps} steps: V4-Core u=0.0 vs u=+1e-5 vs u=-1e-5)...")
    scenarios = [
        ("building_train_5", "singapore_4"),
        ("building_train_8", "fairbanks_8"),
    ]
    cases = [
        ("v4_core", 0.0),
        ("v5_u_zero", 0.0),
        ("v5_u_pos_1e5", +1e-5),
        ("v5_u_neg_1e5", -1e-5),
    ]
    jobs = [(b, w, tag, u_val, num_steps) for (b, w) in scenarios for (tag, u_val) in cases]
    t0 = time.time()
    max_workers = min(len(jobs), max(1, (os.cpu_count() or 4) - 2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        rows = list(ex.map(_eval_continuity_case, jobs))

    by_sc: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_sc.setdefault(r["scenario"], {})[r["tag"]] = r

    print(f"  Completed {len(jobs)} runs in {time.time() - t0:.1f}s:")
    print(f"  {'Scenario':30s} | {'V4-Core (0)':>12s} | {'V5 (0.0)':>12s} | {'V5 (+1e-5)':>12s} | {'d(+1e-5)':>9s} | {'V5 (-1e-5)':>12s} | {'d(-1e-5)':>9s} | {'Guard':>5s}")
    print("  " + "-" * 116)

    summary_out: dict[str, dict] = {}
    for b, w in scenarios:
        sc = f"{b}/{w}"
        m = by_sc[sc]
        v4_kps = m["v4_core"]["kaggle_per_step"]
        v5_0_kps = m["v5_u_zero"]["kaggle_per_step"]
        v5_p_kps = m["v5_u_pos_1e5"]["kaggle_per_step"]
        v5_n_kps = m["v5_u_neg_1e5"]["kaggle_per_step"]

        dp_0 = 100.0 * (v5_0_kps - v4_kps) / max(v4_kps, 1e-12)
        dp_p = 100.0 * (v5_p_kps - v4_kps) / max(v4_kps, 1e-12)
        dp_n = 100.0 * (v5_n_kps - v4_kps) / max(v4_kps, 1e-12)
        tot_guard = sum(int(m[k]["guarded_steps"]) for k in m)

        print(
            f"  {sc:30s} | {v4_kps:12.6f} | {v5_0_kps:12.6f} | "
            f"{v5_p_kps:12.6f} | {dp_p:+8.4f}% | {v5_n_kps:12.6f} | {dp_n:+8.4f}% | {tot_guard:5d}"
        )
        assert tot_guard == 0, f"Guarded steps != 0 on {sc}: {tot_guard}"
        assert abs(dp_0) < 1e-7, f"u=0 mismatch on {sc}: {dp_0}%"
        assert abs(dp_p) < 0.05, f"Discontinuity at u=+1e-5 on {sc}: {dp_p:+.4f}% (limit < 0.05%)"
        assert abs(dp_n) < 0.05, f"Discontinuity at u=-1e-5 on {sc}: {dp_n:+.4f}% (limit < 0.05%)"
        assert m["v5_u_pos_1e5"]["rl_active_steps"] == num_steps
        assert m["v5_u_neg_1e5"]["rl_active_steps"] == num_steps

        summary_out[sc] = {
            "v4_core": v4_kps,
            "v5_zero": v5_0_kps,
            "v5_pos_1e5": v5_p_kps,
            "delta_pos_pct": round(dp_p, 6),
            "v5_neg_1e5": v5_n_kps,
            "delta_neg_pct": round(dp_n, 6),
            "guarded_steps": tot_guard,
        }
    return summary_out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only-continuity-2880", action="store_true")
    ap.add_argument("--steps", type=int, default=2880)
    args = ap.parse_args()

    if args.only_continuity_2880:
        r4 = test_4_zero_init_continuity_2880(num_steps=args.steps)
        print("\nZERO-INIT CONTINUITY SMOKE TEST PASSED 100% (< 0.05%, guarded_steps=0)!")
    else:
        r1 = test_1_zero_init_and_torch_numpy_parity()
        r2 = test_2_latency_and_extreme_stress()
        r3 = test_3_gaming_mode_ram_cpu_gpu_audit()
        report = {"test_1_parity": r1, "test_2_latency_stress": r2, "test_3_gaming_mode_audit": r3}
        out_file = PROJECT_ROOT / "v5_unit_and_resource_report.json"
        out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\n" + "=" * 88)
        print("ALL STAGE 4.1 UNIT-TESTS & GAMING-MODE RESOURCE BENCHMARKS PASSED 100%!")
        print(f"Saved report -> {out_file}")
        print("=" * 88)
