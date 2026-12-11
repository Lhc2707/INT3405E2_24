#!/usr/bin/env python3
"""Asymmetric Per-AHU RL Environment & Windows-Safe SubprocVecEnv (`v5_rl_env.py`).

NOTE: Workers intentionally NEVER import PyTorch (`torch`) so each worker process
keeps a minimal pure-NumPy + simulator footprint (`~240-420 MB` RSS), guaranteeing
total RAM `< 2.8 GB` across Main + 3 Workers in `--gaming-mode`.

Features:
- Strict 1-building-in-RAM lazy lifecycle: on `reset()`, completely destroys the
  previous `HybridActionEnvironment` (`del env`, `gin.clear_config()`, `gc.collect()`)
  before instantiating the next sampled building.
- Asymmetric CTDE observations:
  * Actor receives ONLY Kaggle-legal `(global_obs [24], ahu_obs [K, 20])`.
  * Critic additionally receives simulator-privileged ground-truth
    `(priv_global [6], priv_ahu [K, 4])`: true per-AHU occupied-room fraction
    `O_{ahu,k}`, true whole-building occupancy fraction, true wall thermal mass
    temperature, and true envelope `U` (`W/m^2K`).
- Anti-cheat-safe Windows resource locking (`IDLE_PRIORITY_CLASS = 0x00000040` +
  CPU affinity `[8, 9, 10, 11]` on 12-thread i5-12400F) touching ONLY `os.getpid()`
  (never scans or opens handles to any external system process).
"""

from __future__ import annotations

import os

# Lock single-threaded BLAS / OpenMP / Numba BEFORE importing NumPy or simulator
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import ctypes
import gc
import multiprocessing as mp
from multiprocessing.connection import Connection
import random
import re
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v5 import (  # noqa: E402
    AHU_OBS_DIM,
    GLOBAL_ACT_DIM,
    GLOBAL_OBS_DIM,
    PER_AHU_ACT_DIM,
    HybridV5Policy,
)
from v5_data_pool import RolloutSliceSpec, ScenarioMeta  # noqa: E402

PRIV_GLOBAL_DIM = 6
PRIV_AHU_DIM = 4

# Windows Priority Class constants (Win32 API)
IDLE_PRIORITY_CLASS = 0x00000040
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def compute_gaming_affinity_cpus(logical_cpus: int | None = None) -> list[int]:
    """Return the last logical cores reserved for background training in `--gaming-mode`.

    On 12-thread i5-12400F (`logical_cpus == 12`), returns `[8, 9, 10, 11]`
    (bitmask `0xF00`), leaving physical cores 0..3 (threads `0..7`) 100% free for
    Windows, Vanguard/EA AntiCheat, and Valorant / FC Online.
    """
    n_cpu = int(logical_cpus or os.cpu_count() or 4)
    if n_cpu >= 12:
        return list(range(n_cpu - 4, n_cpu))
    if n_cpu >= 6:
        return list(range(n_cpu - 2, n_cpu))
    if n_cpu >= 4:
        return [n_cpu - 2, n_cpu - 1]
    return list(range(n_cpu))


def compute_overnight_affinity_cpus(logical_cpus: int | None = None) -> list[int] | None:
    """Optional affinity for `--overnight-mode` (leave all cores or reserve 0..1 on >=12 threads)."""
    n_cpu = int(logical_cpus or os.cpu_count() or 4)
    if n_cpu >= 12:
        # Leave 2 threads responsive for Windows desktop/OS services while giving 10 threads to training
        return list(range(2, n_cpu))
    return None


def apply_process_resource_limits(
    *,
    gaming_mode: bool = False,
    overnight_mode: bool = False,
    explicit_affinity: list[int] | None = None,
) -> dict[str, Any]:
    """Apply OS priority & CPU affinity ONLY to the current process (`os.getpid()`).

    Strictly touches ONLY `GetCurrentProcess()` / `psutil.Process(os.getpid())` —
    never queries or enumerates any other process on the machine.
    """
    pid = os.getpid()
    applied_priority = "NORMAL"
    applied_priority_hex = "0x00000020"
    applied_affinity: list[int] | None = None

    target_affinity = explicit_affinity
    if target_affinity is None:
        if gaming_mode:
            target_affinity = compute_gaming_affinity_cpus()
        elif overnight_mode:
            target_affinity = compute_overnight_affinity_cpus()

    if sys.platform == "win32":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetPriorityClass.restype = ctypes.c_int
        kernel32.GetPriorityClass.argtypes = [ctypes.c_void_p]
        kernel32.GetPriorityClass.restype = ctypes.c_uint32
        kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = ctypes.c_int
        kernel32.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        kernel32.GetProcessAffinityMask.restype = ctypes.c_int

        handle = kernel32.GetCurrentProcess()
        if gaming_mode:
            ok = kernel32.SetPriorityClass(handle, IDLE_PRIORITY_CLASS)
            if ok:
                applied_priority = "IDLE_PRIORITY_CLASS"
                applied_priority_hex = hex(IDLE_PRIORITY_CLASS)
        elif overnight_mode:
            ok = kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
            if ok:
                applied_priority = "BELOW_NORMAL_PRIORITY_CLASS"
                applied_priority_hex = hex(BELOW_NORMAL_PRIORITY_CLASS)

        if target_affinity:
            mask = 0
            for c in target_affinity:
                mask |= (1 << int(c))
            res = kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))
            if res:
                applied_affinity = list(target_affinity)

        # Read back actual OS priority class & affinity mask from kernel32 for ground-truth verification
        actual_prio = int(kernel32.GetPriorityClass(handle))
        applied_priority_hex = hex(actual_prio)
        if actual_prio == IDLE_PRIORITY_CLASS:
            applied_priority = "IDLE_PRIORITY_CLASS"
        elif actual_prio == BELOW_NORMAL_PRIORITY_CLASS:
            applied_priority = "BELOW_NORMAL_PRIORITY_CLASS"

        proc_mask = ctypes.c_size_t(0)
        sys_mask = ctypes.c_size_t(0)
        if kernel32.GetProcessAffinityMask(handle, ctypes.byref(proc_mask), ctypes.byref(sys_mask)):
            m_val = int(proc_mask.value)
            applied_affinity = [i for i in range(64) if (m_val & (1 << i))]
    else:
        # Linux / Kaggle fallback
        try:
            if gaming_mode:
                os.nice(19)
                applied_priority = "NICE_19"
            elif overnight_mode:
                os.nice(5)
                applied_priority = "NICE_5"
        except OSError:
            pass
        if target_affinity and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, set(target_affinity))
                applied_affinity = sorted(os.sched_getaffinity(0))
            except OSError:
                pass

    return {
        "pid": pid,
        "priority_name": applied_priority,
        "priority_hex": applied_priority_hex,
        "cpu_affinity": applied_affinity,
    }


def _parse_gin_int(gin_path: Path, pattern: str, default: int) -> int:
    try:
        text = gin_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(pattern, text)
        if m:
            return int(m.group(1))
    except OSError:
        pass
    return default


class V5SingleBuildingWorkerEnv:
    """Stateful lazy-loading single-building RL wrapper holding at most 1 live simulator in RAM."""

    def __init__(self, ema_alpha: float = 0.35) -> None:
        self.ema_alpha = float(ema_alpha)
        self.env: Any = None
        self.policy: HybridV5Policy | None = None
        self.action_spec: Any = None
        self.current_spec: RolloutSliceSpec | None = None
        self._current_gin_path: str | None = None
        self._base_start_timestamp: pd.Timestamp | None = None
        self._convection_seed: int = 5
        self._occupancy_seed: int = 17321
        self._wall_flat_idx: np.ndarray | None = None
        self._zone_room_ids: list[str] = []
        self._true_facade_u: float = 1.45
        self._work_occ: float = 2.0

        self._last_raw_obs: np.ndarray | None = None
        self._steps_run: int = 0
        self._max_steps: int = 1440
        self._episode_reward: float = 0.0

    def close_current_env(self) -> None:
        """Completely free the active simulator and trigger GC so RSS never accumulates."""
        self._last_raw_obs = None
        self._wall_flat_idx = None
        self._zone_room_ids = []
        if self.policy is not None:
            self.policy = None
        if self.env is not None:
            try:
                if hasattr(self.env, "close"):
                    self.env.close()
            except Exception:
                pass
            self.env = None
        self.action_spec = None
        self._current_gin_path = None
        try:
            import gin
            gin.clear_config()
        except Exception:
            pass
        gc.collect()
        # Return freed CRT heap pages to Windows 10 physical RAM immediately on building swap
        if sys.platform == "win32":
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
                k32.SetProcessWorkingSetSize.restype = ctypes.c_int
                minus_one = ctypes.c_size_t(-1)
                k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), minus_one, minus_one)
            except Exception:
                pass

    def _load_building(self, sc: ScenarioMeta) -> None:
        from smart_buildings.evaluate import (
            create_building_meta_data,
            load_hybrid_environment,
        )
        from smart_buildings.smart_control.simulator import constants as sim_constants

        # Strictly destroy previous building BEFORE loading next one
        self.close_current_env()

        gin_path = Path(sc.gin_path)
        scenario_dir = Path(sc.scenario_dir)
        self._convection_seed = _parse_gin_int(
            gin_path, r"StochasticConvectionSimulator\.seed\s*=\s*(\d+)", 5
        )
        self._occupancy_seed = _parse_gin_int(
            gin_path, r"RandomizedArrivalDepartureOccupancy\.seed\s*=\s*(\d+)", 17321
        )

        # Ensure numba single-thread inside lazily imported simulator
        try:
            import numba
            numba.set_num_threads(1)
        except Exception:
            pass

        cwd_before = Path.cwd()
        try:
            # Ensure relative paths inside shipped `config.gin` resolve cleanly from `starter-kit`
            os.chdir(PROJECT_ROOT)
            env = load_hybrid_environment(gin_path)
        finally:
            os.chdir(cwd_before)

        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, scenario_dir)
        spec = env.action_spec()
        pol = HybridV5Policy(meta, spec, ema_alpha=self.ema_alpha, enable_residual_rl=True)

        self.env = env
        self.action_spec = spec
        self.policy = pol
        self._current_gin_path = sc.gin_path
        self._base_start_timestamp = env.building.simulator._start_timestamp
        self._true_facade_u = float(sc.facade_u)
        self._work_occ = float(max(1, sc.work_occupancy))

        # Precompute compact wall CV indices (<= 2048 CVs) & room ID mapping for fast (< 0.1 ms) privileged Critic obs
        sim_bldg = env.building.simulator.building
        cv_type = np.asarray(sim_bldg.cv_type)
        wall_mask = cv_type == sim_constants.LABEL_FOR_WALLS
        flat_walls = np.flatnonzero(wall_mask.ravel())
        if flat_walls.size > 2048:
            step = max(1, flat_walls.size // 2048)
            flat_walls = flat_walls[::step]
        self._wall_flat_idx = flat_walls

        room_dict = sim_bldg.room_dict
        zone_rooms: list[str] = []
        for zname in pol.zones:
            cand = zname.replace("VAV_", "room_")
            if cand in room_dict:
                zone_rooms.append(cand)
            elif zname in room_dict:
                zone_rooms.append(zname)
            else:
                digits = "".join(ch for ch in zname if ch.isdigit())
                fallback_r = f"room_{digits}"
                zone_rooms.append(fallback_r if fallback_r in room_dict else cand)
        self._zone_room_ids = zone_rooms
        gc.collect()
        if sys.platform == "win32":
            try:
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
                k32.SetProcessWorkingSetSize.restype = ctypes.c_int
                minus_one = ctypes.c_size_t(-1)
                k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), minus_one, minus_one)
            except Exception:
                pass

    def _reseed_simulator(self, seed_offset: int) -> None:
        from smart_buildings.smart_control.simulator.stochastic_convection_simulator import (
            _seed_kernel_rng,
        )

        conv_seed = int(self._convection_seed + seed_offset)
        occ_seed = int(self._occupancy_seed + seed_offset)
        random.seed(conv_seed)
        _seed_kernel_rng(conv_seed)

        occ = getattr(self.env.building, "_occupancy", None)
        if occ is not None:
            if hasattr(occ, "_random_state"):
                occ._random_state = np.random.RandomState(occ_seed)
            if hasattr(occ, "_zone_occupants"):
                occ._zone_occupants = {}
            if hasattr(occ, "_occupancy_cache_key"):
                occ._occupancy_cache_key = None
            if hasattr(occ, "_occupancy_cache"):
                occ._occupancy_cache = {}

    def _extract_privileged_critic_obs(self) -> tuple[np.ndarray, np.ndarray]:
        """Extract ground-truth occupancy, wall mass temperature, and facade U for Asymmetric Critic."""
        assert self.env is not None and self.policy is not None
        pol = self.policy
        sim = self.env.building.simulator
        sim_bldg = sim.building
        k_ahus = max(1, pol.na)

        t_start = sim.current_timestamp
        t_end = t_start + pd.Timedelta(seconds=float(sim.time_step_sec))
        occ_model = self.env.building.occupancy

        z_occ = np.zeros(pol.nz, dtype=np.float32)
        for idx, r_id in enumerate(self._zone_room_ids):
            try:
                z_occ[idx] = float(occ_model.average_zone_occupancy(r_id, t_start, t_end))
            except Exception:
                z_occ[idx] = 0.0

        z_temps = pol.seen if pol.seen is not None else np.full(pol.nz, 295.0)
        mean_air_t = float(np.mean(z_temps))
        if self._wall_flat_idx is not None and self._wall_flat_idx.size > 0:
            wall_mean_t = float(np.mean(sim_bldg.temp.ravel()[self._wall_flat_idx]))
        else:
            wall_mean_t = mean_air_t

        bldg_occ_room_frac = float(np.mean(z_occ > 0.01)) if pol.nz > 0 else 0.0
        bldg_occ_people_frac = float(np.sum(z_occ)) / max(1.0, float(pol.nz) * self._work_occ)
        occ_c_flag = 1.0 if float(getattr(self.env, "occupancy_normalization_constant", 0.0)) > 0.0 else 0.0

        priv_global = np.array([
            np.clip(bldg_occ_room_frac, 0.0, 1.0),
            np.clip(bldg_occ_people_frac, 0.0, 1.5),
            np.clip((wall_mean_t - 295.0) / 10.0, -3.0, 3.0),
            np.clip((wall_mean_t - mean_air_t) / 3.0, -3.0, 3.0),
            np.clip((self._true_facade_u - 1.50) / 0.60, -1.5, 1.5),
            0.5 * occ_c_flag + 0.5 * (self._work_occ - 1.5),
        ], dtype=np.float32)

        priv_ahu = np.zeros((k_ahus, PRIV_AHU_DIM), dtype=np.float32)
        for a in range(pol.na):
            group = pol.members[a]
            if not group.size:
                continue
            og = z_occ[group]
            tg = z_temps[group]
            priv_ahu[a, 0] = float(np.mean(og > 0.01))
            priv_ahu[a, 1] = np.clip(float(np.mean(og)) / self._work_occ, 0.0, 1.5)
            priv_ahu[a, 2] = 1.0 if float(np.sum(og)) <= 0.01 else 0.0
            priv_ahu[a, 3] = np.clip((wall_mean_t - float(np.mean(tg))) / 3.0, -3.0, 3.0)

        return priv_global, priv_ahu

    def reset_with_spec(self, spec: RolloutSliceSpec) -> dict[str, Any]:
        """Load (or reuse/free) the building in `spec` and return initial asymmetric obs dict."""
        # Always tear down previous building when switching config.gin to prevent RAM growth
        if self.env is None or self._current_gin_path != spec.scenario.gin_path:
            self._load_building(spec.scenario)

        assert self.env is not None and self.policy is not None and self._base_start_timestamp is not None
        self.current_spec = spec
        self._max_steps = int(spec.episode_steps)

        # Configure occupancy normalizer C in {0.0, 125.0}
        self.env.occupancy_normalization_constant = float(spec.occ_norm)
        self.env._occupancy_normalization_constant = 125.0

        step_sec = float(self.env.building.simulator.time_step_sec)
        self.env.building.simulator._start_timestamp = (
            self._base_start_timestamp
            + pd.Timedelta(seconds=int(spec.start_offset_steps) * step_sec)
        )
        self._reseed_simulator(int(spec.seed_offset))

        raw_obs, _ = self.env.reset()
        self.policy.reset()
        self._last_raw_obs = raw_obs
        self._steps_run = 0
        self._episode_reward = 0.0

        g_obs, a_obs = self.policy.prepare_rl_step(raw_obs)
        p_glob, p_ahu = self._extract_privileged_critic_obs()
        return {
            "global_obs": g_obs,
            "ahu_obs": a_obs,
            "priv_global": p_glob,
            "priv_ahu": p_ahu,
            "num_ahus": int(a_obs.shape[0]),
            "scenario_id": spec.scenario.scenario_id,
            "nz": int(self.policy.nz),
        }

    def step(self, u_ahu: np.ndarray, u_glob: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Complete step `t` with RL actions `(u_ahu, u_glob)` and prepare step `t+1` observations."""
        from smart_buildings.evaluate import validate_action

        if self.env is None or self.policy is None or self._last_raw_obs is None:
            raise RuntimeError("reset_with_spec() must be called before step().")

        raw_sim_act = self.policy.finish_rl_step(u_ahu, u_glob)
        valid_act = validate_action(raw_sim_act, self.action_spec)
        next_raw_obs, reward, env_term, env_trunc, _ = self.env.step(valid_act)

        r_val = float(reward)
        self._episode_reward += r_val
        self._steps_run += 1
        self._last_raw_obs = next_raw_obs

        terminated = bool(env_term)
        truncated = bool(env_trunc)
        if not (terminated or truncated) and self._steps_run >= self._max_steps:
            if self._steps_run >= 8640:
                terminated = True
            else:
                truncated = True

        # Prepare step `t+1` observations (needed both for rollout next-obs and GAE bootstrap value!)
        g_obs, a_obs = self.policy.prepare_rl_step(next_raw_obs)
        p_glob, p_ahu = self._extract_privileged_critic_obs()

        obs_dict = {
            "global_obs": g_obs,
            "ahu_obs": a_obs,
            "priv_global": p_glob,
            "priv_ahu": p_ahu,
            "num_ahus": int(a_obs.shape[0]),
            "scenario_id": self.current_spec.scenario.scenario_id if self.current_spec else "",
            "nz": int(self.policy.nz),
        }
        info = {
            "steps_run": self._steps_run,
            "episode_reward": self._episode_reward,
            "kaggle_per_step": (-self._episode_reward) / max(1, self._steps_run),
            "guarded_steps": int(self.policy.stats.get("guarded_steps", 0)),
            "scenario_id": obs_dict["scenario_id"],
        }
        return obs_dict, r_val, terminated, truncated, info


def _worker_main(
    conn: Connection,
    worker_id: int,
    gaming_mode: bool,
    overnight_mode: bool,
    ema_alpha: float,
) -> None:
    """Isolated subprocess worker loop (1 building at a time, zero PyTorch imported)."""
    res_info = apply_process_resource_limits(
        gaming_mode=gaming_mode,
        overnight_mode=overnight_mode,
    )
    worker_env = V5SingleBuildingWorkerEnv(ema_alpha=ema_alpha)
    try:
        while True:
            try:
                cmd, payload = conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                break

            if cmd == "ping_info":
                import psutil
                p = psutil.Process(os.getpid())
                conn.send((
                    "ok",
                    {
                        **res_info,
                        "worker_id": worker_id,
                        "rss_mb": p.memory_info().rss / (1024.0 * 1024.0),
                        "torch_imported": ("torch" in sys.modules),
                    },
                ))
            elif cmd == "reset":
                spec: RolloutSliceSpec = payload
                obs_dict = worker_env.reset_with_spec(spec)
                conn.send(("ok", obs_dict))
            elif cmd == "step":
                u_ahu, u_glob = payload
                out = worker_env.step(u_ahu, u_glob)
                conn.send(("ok", out))
            elif cmd == "eval_episode":
                # Run an entire deterministic evaluation episode inside the worker with zero IPC per step!
                sc_meta, num_steps, occ_norm, actor_weights_dict, compare_v4_core = payload
                res = _run_worker_eval_episode(
                    worker_env=worker_env,
                    sc_meta=sc_meta,
                    num_steps=num_steps,
                    occ_norm=occ_norm,
                    actor_weights_dict=actor_weights_dict,
                    compare_v4_core=compare_v4_core,
                )
                conn.send(("ok", res))
            elif cmd == "free_ram":
                worker_env.close_current_env()
                conn.send(("ok", True))
            elif cmd == "close":
                worker_env.close_current_env()
                conn.send(("ok", True))
                break
            else:
                conn.send(("err", f"Unknown command: {cmd!r}"))
    except Exception:
        try:
            conn.send(("err", traceback.format_exc()))
        except Exception:
            pass
    finally:
        worker_env.close_current_env()
        try:
            conn.close()
        except Exception:
            pass


def _run_worker_eval_episode(
    worker_env: V5SingleBuildingWorkerEnv,
    sc_meta: ScenarioMeta,
    num_steps: int,
    occ_norm: float,
    actor_weights_dict: dict[str, np.ndarray] | None,
    compare_v4_core: bool = False,
) -> dict[str, Any]:
    """Run deterministic pure-NumPy evaluation inside a worker without allocating extra processes."""
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    worker_env.close_current_env()
    gin_path = Path(sc_meta.gin_path)
    scenario_dir = Path(sc_meta.scenario_dir)

    cwd_before = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        env = load_hybrid_environment(gin_path)
    finally:
        os.chdir(cwd_before)

    env.metrics_path = None
    if occ_norm > 0.0:
        env.occupancy_normalization_constant = float(occ_norm)
    env._occupancy_normalization_constant = 125.0

    meta = create_building_meta_data(env, scenario_dir)
    spec = env.action_spec()

    if compare_v4_core:
        from my_policy_v4 import BreakthroughV4Policy
        pol: Any = BreakthroughV4Policy(
            meta, spec,
            enable_gen_fix=True,
            enable_pump_boiler_u=True,
            enable_precool=True,
            enable_occ_gating=False,
        )
    else:
        pol = HybridV5Policy(
            meta, spec,
            weights_dict=actor_weights_dict,
            ema_alpha=worker_env.ema_alpha,
            enable_residual_rl=True,
        )

    obs, _ = env.reset()
    total_reward = 0.0
    steps_run = 0
    for _ in range(int(num_steps)):
        raw_act = pol.get_action(obs)
        act = validate_action(raw_act, spec)
        obs, reward, term, trunc, _ = env.step(act)
        total_reward += float(reward)
        steps_run += 1
        if term or trunc:
            break

    guarded = int(pol.stats.get("guarded_steps", 0))
    nz = int(pol.nz)
    na = int(pol.na)

    del pol, env
    try:
        import gin
        gin.clear_config()
    except Exception:
        pass
    gc.collect()

    return {
        "scenario_id": sc_meta.scenario_id,
        "nz": nz,
        "na": na,
        "steps": steps_run,
        "occ_norm": occ_norm,
        "total_reward": total_reward,
        "kaggle_per_step": (-total_reward) / max(1, steps_run),
        "guarded_steps": guarded,
    }


class V5SubprocVecEnv:
    """Windows `spawn`-compatible vectorized environment with clean Ctrl+C teardown."""

    def __init__(
        self,
        num_envs: int,
        *,
        gaming_mode: bool = False,
        overnight_mode: bool = False,
        ema_alpha: float = 0.35,
    ) -> None:
        self.num_envs = int(num_envs)
        self.gaming_mode = bool(gaming_mode)
        self.overnight_mode = bool(overnight_mode)
        self.ema_alpha = float(ema_alpha)
        self.closed = False

        ctx = mp.get_context("spawn")
        self._parent_conns: list[Connection] = []
        self._processes: list[mp.Process] = []

        for idx in range(self.num_envs):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_main,
                args=(c_conn, idx, self.gaming_mode, self.overnight_mode, self.ema_alpha),
                daemon=True,
                name=f"V5BuildingWorker-{idx}",
            )
            proc.start()
            c_conn.close()
            self._parent_conns.append(p_conn)
            self._processes.append(proc)

    @property
    def worker_pids(self) -> list[int]:
        return [p.pid for p in self._processes if p.pid is not None and p.is_alive()]

    def _recv_all(self, conns: list[Connection]) -> list[Any]:
        results = []
        for conn in conns:
            status, data = conn.recv()
            if status != "ok":
                raise RuntimeError(f"Subprocess worker error:\n{data}")
            results.append(data)
        return results

    def ping_workers_info(self) -> list[dict[str, Any]]:
        for conn in self._parent_conns:
            conn.send(("ping_info", None))
        return self._recv_all(self._parent_conns)

    def reset_all(self, specs: list[RolloutSliceSpec]) -> list[dict[str, Any]]:
        if len(specs) != self.num_envs:
            raise ValueError(f"Expected {self.num_envs} specs, got {len(specs)}")
        for conn, spec in zip(self._parent_conns, specs):
            conn.send(("reset", spec))
        return self._recv_all(self._parent_conns)

    def reset_one(self, env_idx: int, spec: RolloutSliceSpec) -> dict[str, Any]:
        conn = self._parent_conns[env_idx]
        conn.send(("reset", spec))
        return self._recv_all([conn])[0]

    def step_all(
        self, actions: list[tuple[np.ndarray, np.ndarray]]
    ) -> list[tuple[dict[str, Any], float, bool, bool, dict[str, Any]]]:
        for conn, act_pair in zip(self._parent_conns, actions):
            conn.send(("step", act_pair))
        return self._recv_all(self._parent_conns)

    def evaluate_scenarios(
        self,
        scenarios: list[ScenarioMeta],
        num_steps: int,
        actor_weights_dict: dict[str, np.ndarray] | None,
        *,
        occ_norm: float = 0.0,
        compare_v4_core: bool = False,
    ) -> list[dict[str, Any]]:
        """Evaluate `scenarios` using ONLY the already-running workers (zero extra RAM/processes!)."""
        # Free active training envs in workers before running validation batch so peak RAM stays flat
        for conn in self._parent_conns:
            conn.send(("free_ram", None))
        self._recv_all(self._parent_conns)

        results: list[dict[str, Any]] = []
        queue = list(scenarios)
        idx = 0
        while idx < len(queue):
            batch = queue[idx : idx + self.num_envs]
            active_conns = self._parent_conns[: len(batch)]
            for conn, sc in zip(active_conns, batch):
                conn.send((
                    "eval_episode",
                    (sc, int(num_steps), float(occ_norm), actor_weights_dict, bool(compare_v4_core)),
                ))
            results.extend(self._recv_all(active_conns))
            idx += len(batch)
        return results

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for conn in self._parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for conn in self._parent_conns:
            try:
                if conn.poll(2.0):
                    conn.recv()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._processes:
            try:
                proc.join(timeout=3.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            except Exception:
                pass
