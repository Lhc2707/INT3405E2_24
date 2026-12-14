#!/usr/bin/env python3
"""Full-Covariance Mirrored CMA-ES Trainer for V9 Contextual Physics (`train_v9_cmaes.py`).

Trains the 24-dimensional structured contextual adapter `theta in R^24` of
`BreakthroughV9Policy` on top of `BreakthroughV85Policy` (`V8.5-Core`, `0.011146/step`):
- Population: `lambda = 14` (7 mirrored pairs matching `4 + floor(3 * ln(24)) -> 14`, `mu = 7`).
- Stratified 5-Climate / 5-Building OOD Train Set (`DEFAULT_TRAIN_5_SCENARIOS`, 100%
  disjoint from `VAL_8_SCENARIOS`, covering ALL 5 stations including `singapore`,
  `30..85` zones, `3..9` AHUs, `1..2` occ/zone, and leaky `U = 2.08` facades).
- Multi-stage 5-6 day (`1440..1728` step) random window slicing across early, mid,
  and late stages of the 30-day month with Common Random Numbers (CRN).
- Pure Physical Val OOD Gate: evaluates `cma.mean` (`m`) every `--val-every 5`
  generations across all 8 held-out `VAL_8_SCENARIOS` using `box_alpha = 0.0` so
  genuine OOD records are always promoted without soft-box distortion.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
if os.path.exists("/kaggle"):
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

import argparse
import concurrent.futures
import ctypes
import gc
import hashlib
import json
import math
import multiprocessing as mp
import random
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v8 import decode_v8_params_b64, load_v8_params_npz  # noqa: E402
from my_policy_v8_5 import BreakthroughV85Policy  # noqa: E402
from my_policy_v9 import (  # noqa: E402
    V9_DEFAULT_ANCHOR_B64,
    V9_PARAM_DIM,
    V9_PARAM_NAMES,
    BreakthroughV9Policy,
    encode_v9_weights_b64,
    save_v9_weights_npz,
)

VAL_8_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "atlanta_2"),
    ("building_train_2", "denver_8"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_4", "phoenix_8"),
    ("building_train_8", "phoenix_4"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_5", "singapore_4"),
    ("building_train_7", "atlanta_8"),
)

# 5-climate, 5-building balanced OOD training set (100% disjoint from VAL_8_SCENARIOS)
DEFAULT_TRAIN_5_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_7", "fairbanks_7"),  # Subarctic cold + leaky U=2.08 (50z, 4 AHUs, 1 occ/z, 142k CV)
    ("building_train_1", "denver_7"),     # High-diurnal cold/mixed (39z, 4 AHUs, 3 floors, 2 occ/z, 210k CV)
    ("building_train_2", "phoenix_6"),    # Large 85-zone (9 AHUs) + desert peak heat (2 occ/z, 253k CV)
    ("building_train_8", "singapore_7"),  # Compact 30-zone (3 AHUs) + 24/7 tropical humid cooling (126k CV)
    ("building_train_8", "atlanta_1"),    # Compact 30-zone (3 AHUs) + temperate economizer/TOU (126k CV)
)

_BUILDING_WEIGHT_ORDER: dict[str, int] = {
    "building_train_4": 272,
    "building_train_5": 271,
    "building_train_2": 253,
    "building_train_1": 210,
    "building_train_7": 142,
    "building_train_8": 126,
}

IDLE_PRIORITY_CLASS = 0x00000040
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def compute_gaming_affinity_cpus(logical_cpus: int | None = None) -> list[int]:
    n_cpu = int(logical_cpus or os.cpu_count() or 4)
    if n_cpu >= 12:
        return list(range(n_cpu - 4, n_cpu))
    if n_cpu >= 6:
        return list(range(n_cpu - 2, n_cpu))
    if n_cpu >= 4:
        return [n_cpu - 2, n_cpu - 1]
    return list(range(n_cpu))


def compute_overnight_affinity_cpus(logical_cpus: int | None = None) -> list[int] | None:
    n_cpu = int(logical_cpus or os.cpu_count() or 4)
    if n_cpu >= 12:
        return list(range(2, n_cpu))
    return None


def apply_process_resource_limits(
    *,
    gaming_mode: bool = False,
    overnight_mode: bool = False,
) -> dict[str, Any]:
    pid = os.getpid()
    applied_priority = "NORMAL"
    applied_affinity: list[int] | None = None

    target_affinity: list[int] | None = None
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
            kernel32.SetPriorityClass(handle, IDLE_PRIORITY_CLASS)
        elif overnight_mode:
            kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)

        if target_affinity:
            mask = 0
            for c in target_affinity:
                mask |= 1 << int(c)
            kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))

        actual_prio = int(kernel32.GetPriorityClass(handle))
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

    return {"pid": pid, "priority": applied_priority, "cpu_affinity": applied_affinity}


def _trim_win32_working_set() -> None:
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


def measure_tree_ram_mb() -> float:
    total_bytes = 0
    try:
        me = psutil.Process(os.getpid())
        total_bytes += int(me.memory_info().rss)
        for child in me.children(recursive=True):
            try:
                total_bytes += int(child.memory_info().rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except Exception:
        pass
    return round(total_bytes / (1024.0 * 1024.0), 2)


def _parse_gin_int(gin_path: Path, pattern: str, default: int) -> int:
    try:
        text = gin_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(pattern, text)
        if m:
            return int(m.group(1))
    except OSError:
        pass
    return default


class _SingleScenarioV9Worker:
    """Strict 1-building-in-RAM worker holder for V9 CMA-ES rollouts."""

    def __init__(self, scenarios_root: Path, z_anchor: np.ndarray) -> None:
        self.scenarios_root = scenarios_root
        self.z_anchor = np.asarray(z_anchor, dtype=np.float64).copy()
        self.loaded_key: str | None = None
        self.env: Any = None
        self.meta: dict[str, Any] | None = None
        self.action_spec: Any = None
        self.base_start_ts: pd.Timestamp | None = None
        self.conv_seed: int = 5
        self.occ_seed: int = 17321
        self.v9_policy: BreakthroughV9Policy | None = None

    def close(self) -> None:
        self.v9_policy = None
        self.meta = None
        self.action_spec = None
        self.base_start_ts = None
        if self.env is not None:
            try:
                if hasattr(self.env, "close"):
                    self.env.close()
            except Exception:
                pass
            self.env = None
        self.loaded_key = None
        try:
            import gin
            gin.clear_config()
        except Exception:
            pass
        gc.collect()
        _trim_win32_working_set()

    def ensure_loaded(self, building: str, weather: str) -> None:
        key = f"{building}/{weather}"
        if self.loaded_key == key and self.env is not None:
            return

        from smart_buildings.evaluate import (
            create_building_meta_data,
            load_hybrid_environment,
        )

        self.close()

        sc_dir = self.scenarios_root / building / weather
        gin_path = sc_dir / "config.gin"
        if not gin_path.exists():
            raise FileNotFoundError(f"Scenario config.gin not found: {gin_path}")

        self.conv_seed = _parse_gin_int(gin_path, r"StochasticConvectionSimulator\.seed\s*=\s*(\d+)", 5)
        self.occ_seed = _parse_gin_int(gin_path, r"RandomizedArrivalDepartureOccupancy\.seed\s*=\s*(\d+)", 17321)

        try:
            import numba
            numba.set_num_threads(1)
        except Exception:
            pass

        sb_parent = self.scenarios_root.resolve().parents[1]
        cwd_before = Path.cwd()
        try:
            os.chdir(sb_parent)
            env = load_hybrid_environment(gin_path)
        finally:
            os.chdir(cwd_before)

        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, sc_dir)
        spec = env.action_spec()

        self.env = env
        self.meta = meta
        self.action_spec = spec
        self.base_start_ts = env.building.simulator._start_timestamp
        self.v9_policy = BreakthroughV9Policy(meta, spec, z_anchor=self.z_anchor)
        self.loaded_key = key
        gc.collect()

    def reseed_and_reset(self, start_offset_steps: int, seed_offset: int, occ_norm: float = 0.0) -> np.ndarray:
        from smart_buildings.smart_control.simulator.stochastic_convection_simulator import (
            _seed_kernel_rng,
        )

        assert self.env is not None and self.base_start_ts is not None
        self.env.occupancy_normalization_constant = float(occ_norm)
        self.env._occupancy_normalization_constant = 125.0

        step_sec = float(self.env.building.simulator.time_step_sec)
        self.env.building.simulator._start_timestamp = (
            self.base_start_ts + pd.Timedelta(seconds=int(start_offset_steps) * step_sec)
        )

        c_seed = int(self.conv_seed + seed_offset)
        o_seed = int(self.occ_seed + seed_offset)
        random.seed(c_seed)
        _seed_kernel_rng(c_seed)

        occ = getattr(self.env.building, "_occupancy", None)
        if occ is not None:
            if hasattr(occ, "_random_state"):
                occ._random_state = np.random.RandomState(o_seed)
            if hasattr(occ, "_zone_occupants"):
                occ._zone_occupants = {}
            if hasattr(occ, "_occupancy_cache_key"):
                occ._occupancy_cache_key = None
            if hasattr(occ, "_occupancy_cache"):
                occ._occupancy_cache = {}

        res = self.env.reset()
        return res[0] if isinstance(res, tuple) else res

    def rollout_v9(
        self,
        theta_vec: np.ndarray,
        max_steps: int,
        start_offset_steps: int,
        seed_offset: int,
        occ_norm: float = 0.0,
    ) -> tuple[float, int, int]:
        from smart_buildings.evaluate import validate_action

        assert self.env is not None and self.v9_policy is not None and self.action_spec is not None
        obs = self.reseed_and_reset(start_offset_steps, seed_offset, occ_norm)
        pol = self.v9_policy
        pol.apply_v9_theta(theta_vec)
        pol.reset()

        total_reward = 0.0
        steps_done = 0
        while steps_done < max_steps:
            act = pol.get_action(obs)
            if steps_done == 0:
                act = validate_action(act, self.action_spec)
            obs, reward, term, trunc, _ = self.env.step(act)
            total_reward += float(reward)
            steps_done += 1
            if term or trunc:
                break

        return float(abs(total_reward) / max(1, steps_done)), int(steps_done), int(pol.stats.get("guarded_steps", 0))

    def rollout_v85_exact(
        self,
        max_steps: int,
        start_offset_steps: int,
        seed_offset: int,
        occ_norm: float = 0.0,
    ) -> tuple[float, int, int]:
        from smart_buildings.evaluate import validate_action

        assert self.env is not None and self.meta is not None and self.action_spec is not None
        obs = self.reseed_and_reset(start_offset_steps, seed_offset, occ_norm)
        pol85 = BreakthroughV85Policy(
            self.meta,
            self.action_spec,
            latent_z=self.z_anchor,
            enable_lag_aligned_graph=False,
            enable_verified_1p_release=False,
            enable_selective_pahu_jit=True,
            pahu_min_ahus=8,
            enable_two_pass_shared_pump=True,
            enable_convex_preheat=False,
            enable_convex_preheat_glide=False,
        )

        total_reward = 0.0
        steps_done = 0
        while steps_done < max_steps:
            act = pol85.get_action(obs)
            if steps_done == 0:
                act = validate_action(act, self.action_spec)
            obs, reward, term, trunc, _ = self.env.step(act)
            total_reward += float(reward)
            steps_done += 1
            if term or trunc:
                break

        return float(abs(total_reward) / max(1, steps_done)), int(steps_done), int(pol85.stats.get("guarded_steps", 0))


_WORKER_V9: _SingleScenarioV9Worker | None = None


def _worker_init(scenarios_dir_str: str, z_anchor_list: list[float], gaming_mode: bool, overnight_mode: bool) -> None:
    global _WORKER_V9
    apply_process_resource_limits(gaming_mode=gaming_mode, overnight_mode=overnight_mode)
    _WORKER_V9 = _SingleScenarioV9Worker(Path(scenarios_dir_str), np.asarray(z_anchor_list, dtype=np.float64))


def _worker_eval_chunk(
    task: tuple[str, str, list[tuple[int, list[float]]], int, int, int, float]
) -> list[tuple[int, str, float, int, int]]:
    assert _WORKER_V9 is not None
    building, weather, cand_list, max_steps, start_offset, seed_offset, occ_norm = task
    sc_key = f"{building}/{weather}"
    _WORKER_V9.ensure_loaded(building, weather)

    out: list[tuple[int, str, float, int, int]] = []
    for cid, th_list in cand_list:
        loss_ps, steps_done, guarded = _WORKER_V9.rollout_v9(
            theta_vec=np.asarray(th_list, dtype=np.float64),
            max_steps=max_steps,
            start_offset_steps=start_offset,
            seed_offset=seed_offset,
            occ_norm=occ_norm,
        )
        out.append((int(cid), sc_key, loss_ps, steps_done, guarded))
    return out


def _worker_zero_check(task: tuple[str, str, int, int, int, float]) -> dict[str, Any]:
    assert _WORKER_V9 is not None
    building, weather, max_steps, start_offset, seed_offset, occ_norm = task
    sc_key = f"{building}/{weather}"
    _WORKER_V9.ensure_loaded(building, weather)

    v85_loss, _s1, v85_g = _WORKER_V9.rollout_v85_exact(max_steps, start_offset, seed_offset, occ_norm)
    v9_loss, v9_s, v9_g = _WORKER_V9.rollout_v9(
        np.zeros(V9_PARAM_DIM, dtype=np.float64), max_steps, start_offset, seed_offset, occ_norm
    )
    return {
        "scenario": sc_key,
        "steps": v9_s,
        "v85_loss_per_step": v85_loss,
        "v9_zero_loss_per_step": v9_loss,
        "abs_diff": abs(v9_loss - v85_loss),
        "rel_diff_pct": 100.0 * (v9_loss - v85_loss) / max(v85_loss, 1e-12),
        "v85_guarded": v85_g,
        "v9_guarded": v9_g,
    }


def compute_v9_fitness_loss(
    cand_losses: dict[str, float],
    ref_losses: dict[str, float],
    theta_vec: np.ndarray,
    total_guarded: int,
    *,
    hinge_tol: float = 0.0020,
    hinge_weight: float = 2.5,
    box_radius: float = 1.35,
    box_alpha: float = 0.0006,
) -> dict[str, Any]:
    keys = sorted(ref_losses.keys())
    rels: list[float] = []
    sum_cand = 0.0
    sum_ref = 0.0
    per_sc_rel: dict[str, float] = {}

    for k in keys:
        l_ref = float(ref_losses[k])
        l_c = float(cand_losses[k])
        rel_i = (l_c - l_ref) / max(l_ref, 1e-12)
        rels.append(rel_i)
        per_sc_rel[k] = rel_i
        sum_cand += l_c
        sum_ref += l_ref

    mean_rel = float(np.mean(rels)) if rels else 0.0
    rel_raw = (sum_cand - sum_ref) / max(sum_ref, 1e-12)
    base_obj = 0.5 * mean_rel + 0.5 * rel_raw
    hinge_pen = float(hinge_weight * sum(max(0.0, r - hinge_tol) for r in rels))

    th_arr = np.asarray(theta_vec, dtype=np.float64).reshape(V9_PARAM_DIM)
    excess = np.maximum(0.0, np.abs(th_arr) - box_radius)
    box_pen = float(box_alpha * np.sum(excess ** 2))
    guard_pen = 10.0 * float(total_guarded) if total_guarded > 0 else 0.0

    total_loss = base_obj + hinge_pen + box_pen + guard_pen
    return {
        "loss": float(total_loss),
        "physical_loss": float(base_obj + hinge_pen + guard_pen),
        "base_obj": float(base_obj),
        "mean_rel": float(mean_rel),
        "rel_raw": float(rel_raw),
        "hinge_pen": float(hinge_pen),
        "box_pen": float(box_pen),
        "guard_pen": float(guard_pen),
        "mean_kaggle_per_step": float(sum_cand / max(1, len(keys))),
        "ref_mean_kaggle_per_step": float(sum_ref / max(1, len(keys))),
        "max_regress_rel": float(max(rels)) if rels else 0.0,
        "per_scenario_rel": per_sc_rel,
        "guarded_steps": int(total_guarded),
    }


class FullMirroredCMAES:
    """Hansen Full-Covariance CMA-ES with Mirrored Sampling (`d = 18`, `lambda = 12`, `mu = 6`)."""

    def __init__(
        self,
        dim: int = V9_PARAM_DIM,
        mean0: np.ndarray | None = None,
        sigma0: float = 0.30,
        pop_size: int = 12,
        sigma_min: float = 0.03,
        sigma_max: float = 1.15,
        seed: int = 2026,
    ) -> None:
        if pop_size < 4 or pop_size % 2 != 0:
            raise ValueError("pop_size must be an even integer >= 4.")

        self.dim = int(dim)
        self.pop_size = int(pop_size)
        self.mu = self.pop_size // 2
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.rng = np.random.RandomState(seed)

        self.mean = (
            np.asarray(mean0, dtype=np.float64).reshape(self.dim).copy()
            if mean0 is not None
            else np.zeros(self.dim, dtype=np.float64)
        )
        self.sigma = float(sigma0)
        self.cov = np.eye(self.dim, dtype=np.float64)

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        n = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.c_sigma
        self.c_c = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.c_1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.c_mu = min(
            1.0 - self.c_1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.gen = 0
        self._last_y: np.ndarray | None = None
        self._last_b: np.ndarray | None = None
        self._last_d: np.ndarray | None = None

    def _decompose_cov(self) -> tuple[np.ndarray, np.ndarray]:
        self.cov = 0.5 * (self.cov + self.cov.T)
        eigvals, b_mat = np.linalg.eigh(self.cov)
        eigvals = np.clip(eigvals, 1e-6, 25.0)
        d_vec = np.sqrt(eigvals)
        self.cov = (b_mat * eigvals[None, :]) @ b_mat.T
        self.cov = 0.5 * (self.cov + self.cov.T)
        return b_mat, d_vec

    def ask(self) -> np.ndarray:
        b_mat, d_vec = self._decompose_cov()
        half = self.pop_size // 2
        u_half = self.rng.randn(half, self.dim)
        u = np.empty((self.pop_size, self.dim), dtype=np.float64)
        u[0::2] = u_half
        u[1::2] = -u_half

        bd = b_mat * d_vec[None, :]
        y = u @ bd.T
        self._last_y = y
        self._last_b = b_mat
        self._last_d = d_vec
        return self.mean[None, :] + self.sigma * y

    def tell(self, losses: np.ndarray) -> dict[str, float]:
        if self._last_y is None or self._last_b is None or self._last_d is None:
            raise RuntimeError("ask() must be called before tell().")

        fit = np.asarray(losses, dtype=np.float64).reshape(self.pop_size)
        order = np.argsort(fit)
        top = order[: self.mu]

        y_top = self._last_y[top]
        y_w = np.sum(self.weights[:, None] * y_top, axis=0)
        self.mean = self.mean + self.sigma * y_w
        self.gen += 1

        b_mat, d_vec = self._last_b, self._last_d
        c_inv_sqrt_yw = b_mat @ ((b_mat.T @ y_w) / np.maximum(d_vec, 1e-8))

        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * c_inv_sqrt_yw

        norm_ps = float(np.linalg.norm(self.p_sigma))
        denom = math.sqrt(max(1e-12, 1.0 - (1.0 - self.c_sigma) ** (2 * self.gen)))
        h_sigma = 1.0 if (norm_ps / denom) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n else 0.0

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2.0 - self.c_c) * self.mu_eff
        ) * y_w

        delta_h = (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c)
        rank_one = np.outer(self.p_c, self.p_c)
        rank_mu = np.einsum("i,ij,ik->jk", self.weights, y_top, y_top)

        self.cov = (
            (1.0 - self.c_1 - self.c_mu + self.c_1 * delta_h) * self.cov
            + self.c_1 * rank_one
            + self.c_mu * rank_mu
        )
        self._decompose_cov()

        self.sigma = float(
            np.clip(
                self.sigma * math.exp((self.c_sigma / self.d_sigma) * (norm_ps / self.chi_n - 1.0)),
                self.sigma_min,
                self.sigma_max,
            )
        )
        self._last_y = None
        return {
            "best_batch_loss": float(fit[order[0]]),
            "median_batch_loss": float(np.median(fit)),
            "sigma": float(self.sigma),
            "mean_l2": float(np.linalg.norm(self.mean)),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "pop_size": self.pop_size,
            "gen": self.gen,
            "mean": self.mean.tolist(),
            "sigma": self.sigma,
            "cov": self.cov.tolist(),
            "p_sigma": self.p_sigma.tolist(),
            "p_c": self.p_c.tolist(),
            "rng_state": [
                self.rng.get_state()[0],
                self.rng.get_state()[1].tolist(),
                int(self.rng.get_state()[2]),
                int(self.rng.get_state()[3]),
                float(self.rng.get_state()[4]),
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.gen = int(state["gen"])
        self.mean = np.asarray(state["mean"], dtype=np.float64).reshape(self.dim)
        self.sigma = float(state["sigma"])
        self.cov = np.asarray(state["cov"], dtype=np.float64).reshape(self.dim, self.dim)
        self.p_sigma = np.asarray(state["p_sigma"], dtype=np.float64).reshape(self.dim)
        self.p_c = np.asarray(state["p_c"], dtype=np.float64).reshape(self.dim)
        if "rng_state" in state:
            rs = state["rng_state"]
            self.rng.set_state((str(rs[0]), np.asarray(rs[1], dtype=np.uint32), int(rs[2]), int(rs[3]), float(rs[4])))


class _StickyWorkerPool:
    """Persistent single-worker slot pool that pins 3D PDE buildings in RAM (0 reloads across gens)."""

    def __init__(
        self,
        num_workers: int,
        mp_ctx: Any,
        initargs: tuple[Any, ...],
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.slots = [
            concurrent.futures.ProcessPoolExecutor(
                max_workers=1,
                mp_context=mp_ctx,
                initializer=_worker_init,
                initargs=initargs,
            )
            for _ in range(self.num_workers)
        ]
        self.slot_loaded_key: list[str | None] = [None] * self.num_workers

    def __enter__(self) -> "_StickyWorkerPool":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for ex in self.slots:
            try:
                ex.shutdown(wait=True, cancel_futures=True)
            except TypeError:
                ex.shutdown(wait=True)

    def submit_to_slot(self, slot_idx: int, sc_key: str, fn: Any, arg: Any) -> concurrent.futures.Future:
        self.slot_loaded_key[slot_idx] = sc_key
        return self.slots[slot_idx].submit(fn, arg)

    def map(self, fn: Any, tasks: list[Any]) -> list[Any]:
        futs: list[concurrent.futures.Future] = []
        for idx, t in enumerate(tasks):
            slot = idx % self.num_workers
            sc_key = f"{t[0]}/{t[1]}" if isinstance(t, tuple) and len(t) >= 2 else None
            self.slot_loaded_key[slot] = sc_key
            futs.append(self.slots[slot].submit(fn, t))
        return [f.result() for f in futs]


def evaluate_vectors_parallel(
    executor: _StickyWorkerPool,
    num_workers: int,
    scenarios: list[tuple[str, str]],
    cand_vectors: dict[int, np.ndarray],
    max_steps: int,
    start_offset_steps: int,
    seed_offset: int,
    occ_norm: float = 0.0,
) -> tuple[dict[int, dict[str, float]], dict[int, int]]:
    cand_items = [(int(cid), vec.tolist()) for cid, vec in cand_vectors.items()]
    n_cands = len(cand_items)

    sorted_scs = sorted(
        scenarios,
        key=lambda bw: _BUILDING_WEIGHT_ORDER.get(bw[0], 180),
        reverse=True,
    )
    sc_keys_set = {f"{b}/{w}" for b, w in sorted_scs}

    futures: list[concurrent.futures.Future] = []

    if num_workers >= len(sorted_scs):
        # Allocate proportional persistent worker slots per scenario (e.g. 3,3,2,2,2 across 12 workers)
        cap_per_sc = max(1, n_cands)
        target_active_slots = min(num_workers, len(sorted_scs) * cap_per_sc)
        alloc: dict[str, int] = {f"{b}/{w}": 1 for b, w in sorted_scs}
        used = len(sorted_scs)
        while used < target_active_slots:
            best_sc = None
            best_score = -1.0
            for b, w in sorted_scs:
                sk = f"{b}/{w}"
                if alloc[sk] >= cap_per_sc:
                    continue
                score = float(_BUILDING_WEIGHT_ORDER.get(b, 180)) / float(alloc[sk])
                if score > best_score:
                    best_score = score
                    best_sc = sk
            if best_sc is None:
                break
            alloc[best_sc] += 1
            used += 1

        free_slots = set(range(num_workers))
        assigned_slots: dict[str, list[int]] = {f"{b}/{w}": [] for b, w in sorted_scs}

        # Pass 1: Zero-reload exact cache hits (slots already holding `sk` in RAM!)
        for b, w in sorted_scs:
            sk = f"{b}/{w}"
            need = alloc[sk]
            hits = [s for s in sorted(free_slots) if executor.slot_loaded_key[s] == sk][:need]
            for s in hits:
                assigned_slots[sk].append(s)
                free_slots.remove(s)

        # Pass 2: Fill remaining needed slots preferring unloaded slots, then slots holding non-active buildings
        def _evict_priority(s: int) -> tuple[int, int, int]:
            cur = executor.slot_loaded_key[s]
            if cur is None:
                return (0, 0, s)
            in_active = 1 if cur in sc_keys_set else 0
            cur_bldg = cur.split("/", 1)[0]
            return (1 + in_active, _BUILDING_WEIGHT_ORDER.get(cur_bldg, 180), s)

        for b, w in sorted_scs:
            sk = f"{b}/{w}"
            need = alloc[sk] - len(assigned_slots[sk])
            if need > 0:
                picks = sorted(free_slots, key=_evict_priority)[:need]
                for s in picks:
                    assigned_slots[sk].append(s)
                    free_slots.remove(s)

        for b, w in sorted_scs:
            sk = f"{b}/{w}"
            slots_for_sc = assigned_slots[sk]
            m_slots = len(slots_for_sc)
            for idx_s, s_slot in enumerate(slots_for_sc):
                c0 = (idx_s * n_cands) // m_slots
                c1 = ((idx_s + 1) * n_cands) // m_slots
                sub_cands = cand_items[c0:c1]
                if sub_cands:
                    t = (b, w, sub_cands, int(max_steps), int(start_offset_steps), int(seed_offset), float(occ_norm))
                    futures.append(executor.submit_to_slot(s_slot, sk, _worker_eval_chunk, t))
    else:
        # Fewer workers than scenarios (e.g. 4-worker Kaggle Cloud or 3-worker gaming mode):
        # keep each scenario contiguous and prefer slots already holding that building.
        slot_load = [0.0] * num_workers
        pending_scs: list[tuple[str, str]] = []
        for b, w in sorted_scs:
            sk = f"{b}/{w}"
            hit_slot = next(
                (s for s in range(num_workers) if executor.slot_loaded_key[s] == sk and slot_load[s] == 0.0),
                None,
            )
            if hit_slot is not None:
                t = (b, w, cand_items, int(max_steps), int(start_offset_steps), int(seed_offset), float(occ_norm))
                futures.append(executor.submit_to_slot(hit_slot, sk, _worker_eval_chunk, t))
                slot_load[hit_slot] += float(_BUILDING_WEIGHT_ORDER.get(b, 180) * max(1, n_cands))
            else:
                pending_scs.append((b, w))

        for b, w in pending_scs:
            sk = f"{b}/{w}"
            best_slot = int(np.argmin(slot_load))
            t = (b, w, cand_items, int(max_steps), int(start_offset_steps), int(seed_offset), float(occ_norm))
            futures.append(executor.submit_to_slot(best_slot, sk, _worker_eval_chunk, t))
            slot_load[best_slot] += float(_BUILDING_WEIGHT_ORDER.get(b, 180) * max(1, n_cands))

    losses_by_cand: dict[int, dict[str, float]] = {int(cid): {} for cid in cand_vectors}
    guarded_by_cand: dict[int, int] = {int(cid): 0 for cid in cand_vectors}

    for fut in concurrent.futures.as_completed(futures):
        for cid, sc_key, loss_ps, _steps, guarded in fut.result():
            losses_by_cand[cid][sc_key] = float(loss_ps)
            guarded_by_cand[cid] += int(guarded)

    return losses_by_cand, guarded_by_cand


def resolve_scenarios_dir(custom_dir: str | None = None) -> Path:
    if custom_dir:
        p = Path(custom_dir)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        if p.exists():
            return p.resolve()

    local_p = PROJECT_ROOT / "smart_buildings" / "training_scenarios"
    if local_p.exists():
        return local_p.resolve()

    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for root, dirs, _ in os.walk(kaggle_in):
            if "training_scenarios" in dirs:
                cand = Path(root) / "training_scenarios"
                if (cand / "building_train_1").exists():
                    return cand.resolve()
    raise FileNotFoundError("Could not locate `smart_buildings/training_scenarios`.")


def sample_multistage_train_slice(
    rng: np.random.RandomState,
    gen_idx: int,
    steps_min: int,
    steps_max: int,
    full_month_steps: int = 8640,
) -> tuple[int, int, int]:
    if steps_max <= steps_min:
        ep_steps = int(steps_min)
    else:
        choices = list(range(int(steps_min), int(steps_max) + 1, 144))
        if not choices:
            choices = [int(steps_min), int(steps_max)]
        ep_steps = int(choices[int(rng.randint(0, len(choices)))])

    max_offset = max(0, full_month_steps - ep_steps)
    day_offsets = list(range(0, max_offset + 1, 288))
    if not day_offsets:
        day_offsets = [0]

    n_off = len(day_offsets)
    if n_off >= 3:
        stage = gen_idx % 3
        b0 = (stage * n_off) // 3
        b1 = max(b0 + 1, ((stage + 1) * n_off) // 3)
        stage_offsets = day_offsets[b0:b1]
        start_offset = int(stage_offsets[int(rng.randint(0, len(stage_offsets)))])
    else:
        start_offset = int(day_offsets[int(rng.randint(0, n_off))])

    seed_offset = int((gen_idx * 137 + int(rng.randint(0, 997))) % 10000)
    return ep_steps, start_offset, seed_offset


def parse_scenario_list(raw: str, default: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
    if not raw.strip():
        return list(default)
    out: list[tuple[str, str]] = []
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        b, w = tok.split("/", 1)
        out.append((b.strip(), w.strip()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Covariance Mirrored CMA-ES Trainer for V9 Contextual Physics.")
    parser.add_argument("--generations", type=int, default=35, help="Total CMA-ES generations to run.")
    parser.add_argument("--pop-size", type=int, default=12, help="Mirrored population lambda (default 12 = 6 pairs for d=18).")
    parser.add_argument("--sigma0", type=float, default=0.30, help="Initial contextual step-size sigma0.")
    parser.add_argument("--train-steps-min", type=int, default=1152, help="Min train window steps (4 full days = 1152).")
    parser.add_argument("--train-steps-max", type=int, default=1152, help="Max train window steps (4 full days = 1152).")
    parser.add_argument("--val-every", type=int, default=5, help="Evaluate mean vector `m` on Val OOD every N gens.")
    parser.add_argument("--val-steps", type=int, default=2880, help="Val OOD horizon steps (default 2880 = 10 days).")
    parser.add_argument("--anchor-npz", type=str, default="best_v8_params.npz", help="V8-Local (0.00931) anchor .npz path.")
    parser.add_argument("--train-scenarios", type=str, default="", help="Optional comma-separated B/W override.")
    parser.add_argument("--val-scenarios", type=str, default="", help="Optional comma-separated Val B/W override.")
    parser.add_argument("--scenarios-dir", type=str, default="", help="Path to training_scenarios root.")
    parser.add_argument("--num-workers", type=int, default=0, help="Worker count (0 => auto by mode).")
    parser.add_argument("--gaming-mode", action="store_true", help="Windows gaming-safe mode (3 workers, IDLE_PRIORITY).")
    parser.add_argument("--overnight-mode", action="store_true", help="High-throughput overnight mode (8 workers).")
    parser.add_argument("--max-hours", type=float, default=10.6, help="Safe wall-clock cutoff hours.")
    parser.add_argument("--seed", type=int, default=2026, help="Master random seed.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_v9", help="Directory for V9 checkpoints & logs.")
    parser.add_argument("--best-weights-out", type=str, default="best_v9_weights.npz", help="Output .npz path for best Val `m`.")
    parser.add_argument("--resume", type=str, default="", help="Path to latest_v9_checkpoint.json (or 'auto').")
    parser.add_argument("--verify-zero-regression", action="store_true", help="Verify V9(theta=0) == V8.5-Core and exit.")
    parser.add_argument("--zero-check-steps", type=int, default=576, help="Steps per scenario for --verify-zero-regression.")
    args = parser.parse_args()

    if args.gaming_mode and args.overnight_mode:
        raise ValueError("Choose at most one of --gaming-mode or --overnight-mode.")

    res_info = apply_process_resource_limits(
        gaming_mode=bool(args.gaming_mode),
        overnight_mode=bool(args.overnight_mode),
    )

    if args.num_workers > 0:
        num_workers = int(args.num_workers)
    elif args.gaming_mode:
        num_workers = 3
    elif args.overnight_mode:
        num_workers = min(8, max(2, (os.cpu_count() or 8) - 2))
    else:
        num_workers = min(4, max(1, os.cpu_count() or 4))

    def _resolve_path(raw_p: str) -> Path:
        p = Path(raw_p)
        if p.is_absolute():
            return p
        parts = p.parts
        if parts and parts[0].lower() == PROJECT_ROOT.name.lower():
            return (PROJECT_ROOT.parent / p).resolve()
        return (PROJECT_ROOT / p).resolve()

    anchor_path = _resolve_path(args.anchor_npz)
    if anchor_path.exists():
        z_anchor = load_v8_params_npz(anchor_path)
    else:
        z_anchor = decode_v8_params_b64(V9_DEFAULT_ANCHOR_B64)

    scenarios_dir = resolve_scenarios_dir(args.scenarios_dir)
    train_scenarios = parse_scenario_list(args.train_scenarios, DEFAULT_TRAIN_5_SCENARIOS)
    val_scenarios = parse_scenario_list(args.val_scenarios, VAL_8_SCENARIOS)

    ckpt_dir = _resolve_path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_npz_path = _resolve_path(args.best_weights_out)
    best_npz_path.parent.mkdir(parents=True, exist_ok=True)

    latest_ckpt_path = ckpt_dir / "latest_v9_checkpoint.json"
    best_ckpt_path = ckpt_dir / "best_v9_checkpoint.json"
    history_path = ckpt_dir / "train_v9_history.jsonl"

    stop_requested = False

    def _handle_sig(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    mp_ctx = mp.get_context("spawn")
    t_wall_start = time.perf_counter()
    peak_ram_mb = measure_tree_ram_mb()

    mode_tag = "GAMING" if args.gaming_mode else ("OVERNIGHT" if args.overnight_mode else "STANDARD")
    print(
        f"[V9-CMAES] Mode={mode_tag} | workers={num_workers} | dim={V9_PARAM_DIM} | lambda={args.pop_size} "
        f"| priority={res_info['priority']} | affinity={res_info['cpu_affinity']}",
        flush=True,
    )
    print(f"[V9-CMAES] Scenarios root: {scenarios_dir} | train_scs={len(train_scenarios)} (5 climates)", flush=True)

    with _StickyWorkerPool(
        num_workers=num_workers,
        mp_ctx=mp_ctx,
        initargs=(str(scenarios_dir), z_anchor.tolist(), bool(args.gaming_mode), bool(args.overnight_mode)),
    ) as executor:
        if args.verify_zero_regression:
            print(
                f"[ZERO-CHECK] Verifying BreakthroughV9Policy(theta=0) vs V8.5-Core across "
                f"{len(val_scenarios)} scenarios x {args.zero_check_steps} steps...",
                flush=True,
            )
            t0 = time.perf_counter()
            z_tasks = [(b, w, int(args.zero_check_steps), 0, 0, 0.0) for b, w in val_scenarios]
            rows = list(executor.map(_worker_zero_check, z_tasks))
            peak_ram_mb = max(peak_ram_mb, measure_tree_ram_mb())

            max_abs = 0.0
            max_rel = 0.0
            tot_guard = 0
            for r in rows:
                max_abs = max(max_abs, float(r["abs_diff"]))
                max_rel = max(max_rel, abs(float(r["rel_diff_pct"])))
                tot_guard += int(r["v85_guarded"]) + int(r["v9_guarded"])
                print(
                    f"  {r['scenario']:<28} | V8.5={r['v85_loss_per_step']:.6f} | V9(0)={r['v9_zero_loss_per_step']:.6f} "
                    f"| rel={r['rel_diff_pct']:+.4f}% | guarded={r['v9_guarded']}",
                    flush=True,
                )

            dt = time.perf_counter() - t0
            passed = bool(max_abs <= 1e-12 and tot_guard == 0)
            (ckpt_dir / "zero_regression_v9_report.json").write_text(
                json.dumps(
                    {
                        "steps": int(args.zero_check_steps),
                        "elapsed_s": round(dt, 2),
                        "max_abs_diff": max_abs,
                        "max_rel_diff_pct": max_rel,
                        "total_guarded_steps": tot_guard,
                        "peak_ram_mb": peak_ram_mb,
                        "passed": passed,
                        "rows": rows,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"[ZERO-CHECK] {'PASSED' if passed else 'FAILED'} in {dt:.1f}s | "
                f"max_abs_diff={max_abs:.3e} ({max_rel:.4f}%) | guarded={tot_guard} | peak_ram={peak_ram_mb:.1f} MB",
                flush=True,
            )
            if not passed:
                sys.exit(1)
            return

        cma = FullMirroredCMAES(
            dim=V9_PARAM_DIM,
            sigma0=float(args.sigma0),
            pop_size=int(args.pop_size),
            seed=int(args.seed),
        )
        slice_rng = np.random.RandomState(int(args.seed) + 9137)

        best_val_loss = 0.0  # theta=0 (V8.5-Core) has exact physical Val OOD loss 0.0!
        best_val_theta = np.zeros(V9_PARAM_DIM, dtype=np.float64)
        best_val_gen = 0
        val_ref_losses: dict[str, float] = {}
        train_ref_cache: dict[str, dict[str, float]] = {}

        resume_target: Path | None = None
        if args.resume:
            if args.resume == "auto":
                if latest_ckpt_path.exists():
                    resume_target = latest_ckpt_path
            elif Path(args.resume).exists():
                resume_target = Path(args.resume)

        if resume_target is not None:
            ckpt = json.loads(resume_target.read_text(encoding="utf-8"))
            cma.load_state_dict(ckpt["cma_state"])
            best_val_loss = float(ckpt.get("best_val_loss", 0.0))
            best_val_theta = np.asarray(ckpt.get("best_val_theta", np.zeros(V9_PARAM_DIM)), dtype=np.float64)
            best_val_gen = int(ckpt.get("best_val_gen", 0))
            val_ref_losses = {str(k): float(v) for k, v in ckpt.get("val_ref_losses", {}).items()}
            for _ in range(cma.gen):
                sample_multistage_train_slice(slice_rng, _, args.train_steps_min, args.train_steps_max)
            print(
                f"[RESUME] Loaded {resume_target} at gen={cma.gen} | sigma={cma.sigma:.4f} | "
                f"best_val_loss={best_val_loss:+.6f} (gen {best_val_gen})",
                flush=True,
            )
        else:
            save_v9_weights_npz(best_npz_path, best_val_theta, z_anchor, extra_meta={"val_loss": 0.0, "gen": 0})

        anchor_hash = hashlib.sha256(z_anchor.tobytes()).hexdigest()[:8]
        val_hash_input = json.dumps({"scs": val_scenarios, "steps": int(args.val_steps), "anch": anchor_hash})
        val_cache_hash = hashlib.sha256(val_hash_input.encode("utf-8")).hexdigest()[:12]
        val_ref_cache_file = ckpt_dir / f"val_ref_v85_{args.val_steps}_{val_cache_hash}.json"

        if not val_ref_losses and val_ref_cache_file.exists():
            cached_v = json.loads(val_ref_cache_file.read_text(encoding="utf-8"))
            if int(cached_v.get("val_steps", -1)) == int(args.val_steps):
                val_ref_losses = {str(k): float(v) for k, v in cached_v["losses"].items()}
                print(
                    f"[VAL-REF] Loaded cached theta=0 (V8.5-Core) Val OOD baseline ({len(val_ref_losses)} scenarios @ "
                    f"{args.val_steps} steps, mean={np.mean(list(val_ref_losses.values())):.6f}/step)",
                    flush=True,
                )

        def _ensure_val_reference() -> dict[str, float]:
            nonlocal val_ref_losses, peak_ram_mb
            if len(val_ref_losses) == len(val_scenarios):
                return val_ref_losses
            print(
                f"[VAL-REF] Computing theta=0 (V8.5-Core) Val OOD baseline on {len(val_scenarios)} scenarios x {args.val_steps} steps...",
                flush=True,
            )
            t_vr = time.perf_counter()
            v_losses, v_guard = evaluate_vectors_parallel(
                executor=executor,
                num_workers=num_workers,
                scenarios=val_scenarios,
                cand_vectors={0: np.zeros(V9_PARAM_DIM, dtype=np.float64)},
                max_steps=int(args.val_steps),
                start_offset_steps=0,
                seed_offset=0,
                occ_norm=0.0,
            )
            peak_ram_mb = max(peak_ram_mb, measure_tree_ram_mb())
            if v_guard[0] > 0:
                raise RuntimeError(f"theta=0 baseline had guarded_steps={v_guard[0]} on Val OOD!")
            val_ref_losses = v_losses[0]
            val_ref_cache_file.write_text(
                json.dumps({"val_steps": int(args.val_steps), "losses": val_ref_losses}, indent=2),
                encoding="utf-8",
            )
            print(
                f"[VAL-REF] Ready in {time.perf_counter() - t_vr:.1f}s | "
                f"mean={np.mean(list(val_ref_losses.values())):.6f}/step | peak_ram={peak_ram_mb:.1f} MB",
                flush=True,
            )
            return val_ref_losses

        def _evaluate_mean_on_val_ood(gen_num: int) -> dict[str, Any]:
            nonlocal best_val_loss, best_val_theta, best_val_gen, peak_ram_mb
            ref_map = _ensure_val_reference()
            m_vec = cma.mean.copy()
            t_v0 = time.perf_counter()
            m_losses_map, m_guard_map = evaluate_vectors_parallel(
                executor=executor,
                num_workers=num_workers,
                scenarios=val_scenarios,
                cand_vectors={0: m_vec},
                max_steps=int(args.val_steps),
                start_offset_steps=0,
                seed_offset=0,
                occ_norm=0.0,
            )
            ram_v = measure_tree_ram_mb()
            peak_ram_mb = max(peak_ram_mb, ram_v)
            # Pure physical Val OOD objective (`box_alpha = 0.0` so soft training box never blocks true OOD records!)
            val_fit = compute_v9_fitness_loss(
                cand_losses=m_losses_map[0],
                ref_losses=ref_map,
                theta_vec=m_vec,
                total_guarded=m_guard_map[0],
                box_alpha=0.0,
            )
            dt_v = time.perf_counter() - t_v0
            improved = (val_fit["physical_loss"] < best_val_loss - 1e-7) and (val_fit["guarded_steps"] == 0)
            if improved:
                best_val_loss = float(val_fit["physical_loss"])
                best_val_theta = m_vec.copy()
                best_val_gen = int(gen_num)
                save_v9_weights_npz(
                    best_npz_path,
                    best_val_theta,
                    z_anchor,
                    extra_meta={
                        "val_loss": best_val_loss,
                        "val_mean_kaggle_per_step": val_fit["mean_kaggle_per_step"],
                        "gen": best_val_gen,
                    },
                )
                best_payload = {
                    "gen": best_val_gen,
                    "best_val_loss": best_val_loss,
                    "best_val_theta": best_val_theta.tolist(),
                    "z_anchor": z_anchor.tolist(),
                    "theta_by_name": {n: round(float(best_val_theta[i]), 5) for i, n in enumerate(V9_PARAM_NAMES)},
                    "embedded_b64": encode_v9_weights_b64(best_val_theta, z_anchor, extra_meta={"gen": best_val_gen}),
                    "val_metrics": val_fit,
                    "val_per_scenario_loss": m_losses_map[0],
                }
                best_ckpt_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")

            tag = "NEW BEST `m`!" if improved else "no val gain"
            print(
                f"  [VAL-OOD `m` @ Gen {gen_num:03d}] J_val(m)={val_fit['physical_loss']:+.5f} "
                f"(mean_rel={100.0 * val_fit['mean_rel']:+.3f}%, raw_rel={100.0 * val_fit['rel_raw']:+.3f}%, "
                f"hinge={val_fit['hinge_pen']:.5f}, max_reg={100.0 * val_fit['max_regress_rel']:+.3f}%) | "
                f"kaggle={val_fit['mean_kaggle_per_step']:.6f} vs V8.5={val_fit['ref_mean_kaggle_per_step']:.6f} | "
                f"guarded={val_fit['guarded_steps']} | {dt_v:.1f}s | RAM={ram_v:.0f}MB | {tag}",
                flush=True,
            )
            return {"improved": improved, "val_fit": val_fit, "elapsed_s": round(dt_v, 2)}

        target_gen = int(args.generations)
        last_val_checked_gen = cma.gen

        while cma.gen < target_gen and not stop_requested:
            elapsed_hours = (time.perf_counter() - t_wall_start) / 3600.0
            if elapsed_hours >= float(args.max_hours):
                print(f"[MAX-HOURS] Reached {elapsed_hours:.2f}h >= {args.max_hours:.2f}h cutoff. Stopping cleanly.", flush=True)
                break

            t_g0 = time.perf_counter()
            ep_steps, start_offset, seed_offset = sample_multistage_train_slice(
                slice_rng, cma.gen, int(args.train_steps_min), int(args.train_steps_max)
            )
            slice_key = f"{ep_steps}_{start_offset}_{seed_offset}"

            candidates = cma.ask()
            eval_map: dict[int, np.ndarray] = {i: candidates[i] for i in range(cma.pop_size)}
            if slice_key not in train_ref_cache:
                eval_map[-1] = np.zeros(V9_PARAM_DIM, dtype=np.float64)

            batch_losses_raw, batch_guarded = evaluate_vectors_parallel(
                executor=executor,
                num_workers=num_workers,
                scenarios=train_scenarios,
                cand_vectors=eval_map,
                max_steps=ep_steps,
                start_offset_steps=start_offset,
                seed_offset=seed_offset,
                occ_norm=0.0,
            )

            if -1 in batch_losses_raw:
                train_ref_cache[slice_key] = batch_losses_raw[-1]
            ref_slice_losses = train_ref_cache[slice_key]

            cand_obj = np.zeros(cma.pop_size, dtype=np.float64)
            cand_details: list[dict[str, Any]] = []
            for i in range(cma.pop_size):
                det = compute_v9_fitness_loss(
                    cand_losses=batch_losses_raw[i],
                    ref_losses=ref_slice_losses,
                    theta_vec=candidates[i],
                    total_guarded=batch_guarded[i],
                )
                cand_obj[i] = det["loss"]
                cand_details.append(det)

            upd = cma.tell(cand_obj)
            best_i = int(np.argmin(cand_obj))
            best_det = cand_details[best_i]

            ram_now = measure_tree_ram_mb()
            peak_ram_mb = max(peak_ram_mb, ram_now)
            dt_gen = time.perf_counter() - t_g0

            print(
                f"[Gen {cma.gen:03d}/{target_gen:03d}] slice=({start_offset}..{start_offset + ep_steps}, {ep_steps}st, seed+{seed_offset}) | "
                f"best_J={best_det['loss']:+.5f} (mean_rel={100.0 * best_det['mean_rel']:+.3f}%, raw_rel={100.0 * best_det['rel_raw']:+.3f}%, "
                f"hinge={best_det['hinge_pen']:.5f}) | med_J={upd['median_batch_loss']:+.5f} | "
                f"sigma={upd['sigma']:.4f} | |m|_2={upd['mean_l2']:.3f} | {dt_gen:.1f}s | RAM={ram_now:.0f}MB (peak {peak_ram_mb:.0f}MB)",
                flush=True,
            )

            val_record: dict[str, Any] | None = None
            if args.val_every > 0 and (cma.gen % int(args.val_every) == 0):
                val_record = _evaluate_mean_on_val_ood(cma.gen)
                last_val_checked_gen = cma.gen

            ckpt_payload = {
                "gen": cma.gen,
                "cma_state": cma.state_dict(),
                "z_anchor": z_anchor.tolist(),
                "current_theta_by_name": {n: round(float(cma.mean[i]), 5) for i, n in enumerate(V9_PARAM_NAMES)},
                "best_val_loss": best_val_loss,
                "best_val_gen": best_val_gen,
                "best_val_theta": best_val_theta.tolist(),
                "best_embedded_b64": encode_v9_weights_b64(best_val_theta, z_anchor, extra_meta={"gen": best_val_gen}),
                "val_ref_losses": val_ref_losses,
                "peak_ram_mb": peak_ram_mb,
            }
            tmp_ckpt = ckpt_dir / "latest_v9_checkpoint.json.tmp"
            tmp_ckpt.write_text(json.dumps(ckpt_payload, indent=2), encoding="utf-8")
            tmp_ckpt.replace(latest_ckpt_path)

            hist_row = {
                "gen": cma.gen,
                "slice_start": start_offset,
                "slice_steps": ep_steps,
                "seed_offset": seed_offset,
                "best_batch_loss": best_det["loss"],
                "best_batch_mean_rel": best_det["mean_rel"],
                "best_batch_rel_raw": best_det["rel_raw"],
                "best_batch_hinge": best_det["hinge_pen"],
                "median_batch_loss": upd["median_batch_loss"],
                "sigma": upd["sigma"],
                "mean_l2": upd["mean_l2"],
                "gen_seconds": round(dt_gen, 2),
                "ram_mb": ram_now,
                "peak_ram_mb": peak_ram_mb,
                "val_eval": val_record,
            }
            with history_path.open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(hist_row) + "\n")

        if args.val_every > 0 and cma.gen > last_val_checked_gen and not stop_requested:
            _evaluate_mean_on_val_ood(cma.gen)

    total_min = (time.perf_counter() - t_wall_start) / 60.0
    print(
        f"[V9-CMAES DONE] Completed gen={cma.gen} in {total_min:.2f} min | "
        f"best_val_loss={best_val_loss:+.6f} (gen {best_val_gen}) | "
        f"saved={best_npz_path} | peak_ram={peak_ram_mb:.1f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
