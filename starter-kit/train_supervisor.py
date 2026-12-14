#!/usr/bin/env python3
"""Train the Tier-1 Supervisor MLP (12 -> 16 -> 4) via multi-core Separable CMA-ES.

Optimizes true simulator total reward directly across 4-6 multi-climate scenarios
from `smart_buildings/training_scenarios`, strictly holding out
`building_train_1/atlanta_2` as the Validation scenario (never used in training).

Uses a two-phase Separable CMA-ES schedule (Ros & Hansen 2008) with mirrored
sampling:
  - Phase 1 (Readout discovery, 68 active params W2, b2): rapidly adapts the
    output layer over the 16 nonlinear ReLU basis features with high SNR.
  - Phase 2 (Full-network joint fine-tuning, all 276 params W1, b1, W2, b2):
    jointly refines hidden representations and readout weights end-to-end.

Automatically saves the weights achieving the best Validation reward to `.npz`
and prints the embedded `Base64` string ready for `my_policy.py`.
"""

from __future__ import annotations

import os

# Pin BLAS / OpenMP / Numba to 1 thread per worker process BEFORE importing numpy
# so multi-core ProcessPoolExecutor workers do not thrash CPU threads on Windows.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.my_policy import (  # noqa: E402
    SUP_HID_DIM,
    SUP_IN_DIM,
    SUP_OUT_DIM,
    SUP_PARAM_COUNT,
    encode_supervisor_weights_b64,
    make_zero_init_weights,
    pack_supervisor_weights,
    unpack_supervisor_weights,
)
from supervisory_env import SupervisoryEnv, rollout_supervisor_weights  # noqa: E402

VALIDATION_SCENARIO = ("building_train_1", "atlanta_2")

# Default 5 multi-climate training scenarios spanning all 5 stations
# (atlanta, denver, fairbanks, phoenix, singapore) and 3 distinct buildings.
DEFAULT_TRAIN_SCENARIOS = [
    ("building_train_8", "atlanta_1"),
    ("building_train_7", "denver_5"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_7", "phoenix_3"),
    ("building_train_1", "singapore_8"),
]

N_FIRST_LAYER = SUP_IN_DIM * SUP_HID_DIM + SUP_HID_DIM  # 208
N_READOUT_LAYER = SUP_HID_DIM * SUP_OUT_DIM + SUP_OUT_DIM  # 68

_WORKER_ENV_CACHE: dict[tuple[str, str], SupervisoryEnv] = {}
_WORKER_SCENARIOS_DIR: str = "smart_buildings/training_scenarios"


def _init_worker(scenarios_dir: str) -> None:
    global _WORKER_SCENARIOS_DIR
    _WORKER_SCENARIOS_DIR = scenarios_dir


def _get_worker_env(building: str, weather: str) -> SupervisoryEnv:
    key = (building, weather)
    env = _WORKER_ENV_CACHE.get(key)
    if env is None:
        env = SupervisoryEnv(
            building=building,
            weather=weather,
            scenarios_dir=_WORKER_SCENARIOS_DIR,
        )
        _WORKER_ENV_CACHE[key] = env
    return env


def _eval_task(task: tuple[int, str, str, np.ndarray, int, int]) -> tuple[int, str, float, int]:
    cand_idx, building, weather, theta, max_sim_steps, start_offset_steps = task
    env = _get_worker_env(building, weather)
    res = rollout_supervisor_weights(
        env=env,
        flat_weights=theta,
        max_sim_steps=max_sim_steps,
        start_offset_steps=start_offset_steps,
    )
    return cand_idx, f"{building}/{weather}", float(res["total_reward"]), int(res["sim_steps"])


def build_phase1_readout_scales() -> np.ndarray:
    """Scales for 68 readout parameters (W2: 64, b2: 4) in Phase 1."""
    n_w2 = SUP_HID_DIM * SUP_OUT_DIM
    n_b2 = SUP_OUT_DIM
    return np.concatenate([
        np.full(n_w2, 0.16, dtype=np.float64),
        np.full(n_b2, 0.32, dtype=np.float64),
    ])


def build_phase2_full_scales() -> np.ndarray:
    """Scales for all 276 parameters (W1, b1, W2, b2) in Phase 2."""
    n_w1 = SUP_IN_DIM * SUP_HID_DIM
    n_b1 = SUP_HID_DIM
    n_w2 = SUP_HID_DIM * SUP_OUT_DIM
    n_b2 = SUP_OUT_DIM
    return np.concatenate([
        np.full(n_w1, 0.12, dtype=np.float64),
        np.full(n_b1, 0.08, dtype=np.float64),
        np.full(n_w2, 0.08, dtype=np.float64),
        np.full(n_b2, 0.15, dtype=np.float64),
    ])


class SeparableCMAES:
    """Separable CMA-ES (Ros & Hansen 2008) with mirrored (antithetic) sampling."""

    def __init__(
        self,
        mean0: np.ndarray,
        sigma0: float = 1.0,
        scales0: np.ndarray | None = None,
        pop_size: int = 12,
        seed: int = 2026,
    ) -> None:
        self.dim = int(mean0.size)
        if pop_size < 4:
            raise ValueError("pop_size must be >= 4")
        if pop_size % 2 != 0:
            pop_size += 1
        self.pop_size = int(pop_size)
        self.mu = self.pop_size // 2
        self.rng = np.random.RandomState(seed)

        self.mean = np.asarray(mean0, dtype=np.float64).copy()
        self.sigma = float(sigma0)
        self.diag_d = (
            np.asarray(scales0, dtype=np.float64).copy()
            if scales0 is not None
            else np.ones(self.dim, dtype=np.float64)
        )

        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=np.float64))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = float(1.0 / np.sum(self.weights ** 2))

        n = float(self.dim)
        self.c_sigma = (self.mu_eff + 2.0) / (n + self.mu_eff + 3.0)
        self.d_sigma = (
            1.0
            + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0)
            + self.c_sigma
        )
        self.c_c = 4.0 / (n + 4.0)
        c_cov_base = 2.0 / ((n + math.sqrt(2.0)) ** 2)
        self.c_cov = min(0.5, ((n + 2.0) / 3.0) * c_cov_base * self.mu_eff)
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        self.p_sigma = np.zeros(self.dim, dtype=np.float64)
        self.p_c = np.zeros(self.dim, dtype=np.float64)
        self.gen = 0
        self._last_z: np.ndarray | None = None

    def ask(self) -> np.ndarray:
        half = self.pop_size // 2
        z_half = self.rng.randn(half, self.dim)
        z = np.empty((self.pop_size, self.dim), dtype=np.float64)
        z[0::2] = z_half
        z[1::2] = -z_half
        self._last_z = z
        return self.mean[None, :] + self.sigma * (z * self.diag_d[None, :])

    def tell(self, fitnesses: np.ndarray, parent_fit: float | None = None) -> bool:
        if self._last_z is None:
            raise RuntimeError("ask() must be called before tell().")
        fit = np.asarray(fitnesses, dtype=np.float64).reshape(self.pop_size)
        order = np.argsort(-fit)  # Maximize reward / fitness

        if parent_fit is not None and float(fit[order[0]]) <= parent_fit:
            # Trust-region contraction: no offspring beat the parent ridge,
            # so preserve current mean and shrink step-size to zoom in.
            self.sigma = float(max(0.02, self.sigma * 0.65))
            self._last_z = None
            return False

        if parent_fit is not None:
            better = [idx for idx in order[: self.mu] if float(fit[idx]) > parent_fit]
            top = np.asarray(better, dtype=int)
            raw_w = np.log(len(top) + 0.5) - np.log(np.arange(1, len(top) + 1, dtype=np.float64))
            w_use = raw_w / np.sum(raw_w)
            mu_eff_use = float(1.0 / np.sum(w_use ** 2))
        else:
            top = order[: self.mu]
            w_use = self.weights
            mu_eff_use = self.mu_eff

        z_top = self._last_z[top]
        z_w = np.sum(w_use[:, None] * z_top, axis=0)
        step_w = self.diag_d * z_w
        self.mean = self.mean + self.sigma * step_w

        self.gen += 1
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * mu_eff_use
        ) * z_w

        norm_ps = float(np.linalg.norm(self.p_sigma))
        denom = math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * self.gen))
        h_sigma = (
            1.0
            if (norm_ps / max(denom, 1e-12))
            < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n
            else 0.0
        )

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(
            self.c_c * (2.0 - self.c_c) * mu_eff_use
        ) * step_w

        var = self.diag_d ** 2
        rank_one = self.p_c ** 2
        steps_top = z_top * self.diag_d[None, :]
        rank_mu = np.sum(w_use[:, None] * (steps_top ** 2), axis=0)
        alpha = 1.0 / max(mu_eff_use, 1.0)
        var_new = (1.0 - self.c_cov) * var + self.c_cov * (
            alpha * rank_one + (1.0 - alpha) * rank_mu
        )
        self.diag_d = np.clip(np.sqrt(np.maximum(var_new, 1e-12)), 1e-3, 5.0)

        self.sigma = float(
            np.clip(
                self.sigma
                * math.exp((self.c_sigma / self.d_sigma) * (norm_ps / self.chi_n - 1.0)),
                0.02,
                2.5,
            )
        )
        self._last_z = None
        return True


def parse_scenario_list(items: list[str] | None) -> list[tuple[str, str]]:
    if not items:
        return list(DEFAULT_TRAIN_SCENARIOS)
    parsed: list[tuple[str, str]] = []
    for raw in items:
        parts = raw.replace("\\", "/").strip("/").split("/")
        if len(parts) != 2:
            raise ValueError(f"Scenario must be '<building>/<weather>', got: {raw}")
        parsed.append((parts[0], parts[1]))
    return parsed


def evaluate_population(
    executor: concurrent.futures.ProcessPoolExecutor | None,
    candidates: np.ndarray,
    scenarios: list[tuple[str, str]],
    max_sim_steps: int,
    start_offset_steps: int,
) -> dict[int, dict[str, float]]:
    """Run all (candidate x scenario) rollouts in parallel across CPU workers."""
    tasks = [
        (c_idx, bldg, wthr, candidates[c_idx], max_sim_steps, start_offset_steps)
        for c_idx in range(candidates.shape[0])
        for (bldg, wthr) in scenarios
    ]
    results: dict[int, dict[str, float]] = {
        i: {} for i in range(candidates.shape[0])
    }
    if executor is not None:
        for c_idx, scen_key, reward, _ in executor.map(_eval_task, tasks):
            results[c_idx][scen_key] = reward
    else:
        for task in tasks:
            c_idx, scen_key, reward, _ = _eval_task(task)
            results[c_idx][scen_key] = reward
    return results


def compute_fitness(
    scen_rewards: dict[str, float],
    baseline_rewards: dict[str, float],
    theta: np.ndarray,
    theta0: np.ndarray,
    l2_reg: float,
) -> float:
    """Climate-balanced relative reward gain over zero-init physics baseline."""
    gains = []
    for key, r in scen_rewards.items():
        r0 = baseline_rewards[key]
        scale = max(abs(r0), 0.25)
        gains.append((r - r0) / scale)
    mean_gain = float(np.mean(gains)) if gains else 0.0
    reg_penalty = l2_reg * float(np.mean((theta - theta0) ** 2))
    return mean_gain - reg_penalty


def save_checkpoint(
    out_npz: Path,
    out_meta: Path,
    theta: np.ndarray,
    val_reward_full: float,
    baseline_val_full: float,
    extra: dict[str, Any],
) -> str:
    W1, b1, W2, b2 = unpack_supervisor_weights(theta)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, W1=W1, b1=b1, W2=W2, b2=b2)
    b64 = encode_supervisor_weights_b64(W1, b1, W2, b2)
    meta = {
        "validation_scenario": f"{VALIDATION_SCENARIO[0]}/{VALIDATION_SCENARIO[1]}",
        "baseline_validation_reward_8640": baseline_val_full,
        "best_validation_reward_8640": val_reward_full,
        "improvement_8640": val_reward_full - baseline_val_full,
        "weights_npz": str(out_npz),
        "weights_b64": b64,
        **extra,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return b64


def load_theta_from_npz(npz_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as data:
        return pack_supervisor_weights(data["W1"], data["b1"], data["W2"], data["b2"])


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train SupervisoryHybridPolicy MLP with multi-core Separable CMA-ES."
    )
    parser.add_argument(
        "--train-scenarios",
        nargs="+",
        default=None,
        help="4-6 training scenarios '<building>/<weather>' (must NOT include building_train_1/atlanta_2).",
    )
    parser.add_argument(
        "--scenarios-dir",
        type=str,
        default="smart_buildings/training_scenarios",
        help="Path to generated training_scenarios directory.",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=10,
        help="Total number of CMA-ES generations.",
    )
    parser.add_argument(
        "--phase1-gens",
        type=int,
        default=6,
        help="Generations in Phase 1 (68-dim readout W2, b2 discovery) before Phase 2 (all 276 params).",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=10,
        help="Population size per generation (even integer, mirrored pairs).",
    )
    parser.add_argument(
        "--sigma0",
        type=float,
        default=0.22,
        help="Initial global step-size multiplier.",
    )
    parser.add_argument(
        "--train-steps",
        type=int,
        default=864,
        help="Simulator steps per training episode slice (e.g. 864-1440 = 3-5 days).",
    )
    parser.add_argument(
        "--start-offset-steps",
        type=int,
        default=144,
        help="Start offset in 5-min steps (144 = Sunday 18:00 -> covers Monday warmup + workdays).",
    )
    parser.add_argument(
        "--val-slice-steps",
        type=int,
        default=1440,
        help="Fast validation slice steps on building_train_1/atlanta_2 per generation.",
    )
    parser.add_argument(
        "--val-full-steps",
        type=int,
        default=8640,
        help="Full validation episode steps on building_train_1/atlanta_2 (default: 8640).",
    )
    parser.add_argument(
        "--full-val-every",
        type=int,
        default=3,
        help="Run full 8640-step validation every N generations (and whenever slice improves).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, (os.cpu_count() or 4) // 2)),
        help="Number of parallel CPU worker processes (1 = in-process).",
    )
    parser.add_argument(
        "--l2-reg",
        type=float,
        default=3e-4,
        help="L2 weight-decay regularization toward zero-init weights.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed for CMA-ES.",
    )
    parser.add_argument(
        "--resume-best",
        action="store_true",
        help="Warm-start from existing out-npz/out-json if present and keep best validation score.",
    )
    parser.add_argument(
        "--out-npz",
        type=Path,
        default=PROJECT_ROOT / "best_supervisor_weights.npz",
        help="Output .npz path for best validation weights.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=PROJECT_ROOT / "best_supervisor_checkpoint.json",
        help="Output JSON path with metrics and Base64 weights.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    train_scenarios = parse_scenario_list(args.train_scenarios)

    if VALIDATION_SCENARIO in train_scenarios:
        raise ValueError(
            f"Holdout violation: Validation scenario {VALIDATION_SCENARIO} "
            "must NEVER be included in train_scenarios!"
        )

    phase1_gens = max(0, min(args.phase1_gens, args.generations))

    print("=" * 78)
    print("SUPERVISORY HYBRID RL - TWO-PHASE MULTI-CLIMATE CMA-ES TRAINING")
    print("=" * 78)
    print(f"Validation holdout : {VALIDATION_SCENARIO[0]}/{VALIDATION_SCENARIO[1]}")
    print(f"Training scenarios : {[f'{b}/{w}' for b, w in train_scenarios]}")
    print(
        f"Train slice        : {args.train_steps} sim steps "
        f"({args.train_steps / 288.0:.2f} days, {args.train_steps // 6} macro-steps), "
        f"offset={args.start_offset_steps} steps"
    )
    print(
        f"CMA-ES schedule    : total_gens={args.generations} "
        f"(Phase1 readout 68d: {phase1_gens} gens, Phase2 full 276d: {args.generations - phase1_gens} gens), "
        f"pop_size={args.pop_size}, sigma0={args.sigma0}, workers={args.workers}",
        flush=True,
    )

    W1_0, b1_0, W2_0, b2_0 = make_zero_init_weights(seed=42)
    theta0 = pack_supervisor_weights(W1_0, b1_0, W2_0, b2_0)

    start_theta = theta0.copy()
    prior_best_theta: np.ndarray | None = None
    prior_best_val_full: float | None = None
    if args.resume_best and args.out_npz.exists() and args.out_json.exists():
        try:
            meta_prev = json.loads(args.out_json.read_text(encoding="utf-8"))
            if int(args.val_full_steps) == 8640 and "best_validation_reward_8640" in meta_prev:
                prior_best_theta = load_theta_from_npz(args.out_npz)
                prior_best_val_full = float(meta_prev["best_validation_reward_8640"])
                start_theta = prior_best_theta.copy()
                print(
                    f"[Resume] Loaded prior best checkpoint from {args.out_npz} "
                    f"(VAL_8640={prior_best_val_full:.4f})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Resume] Ignoring unreadable prior checkpoint: {exc}", flush=True)

    t_start = time.time()
    _init_worker(args.scenarios_dir)

    pool_ctx = (
        concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.scenarios_dir,),
        )
        if args.workers > 1
        else None
    )

    try:
        print("\n[Baseline] Evaluating zero-init physics baseline on real environments...", flush=True)
        t0 = time.time()
        val_key = f"{VALIDATION_SCENARIO[0]}/{VALIDATION_SCENARIO[1]}"
        use_val_slice = 0 < args.val_slice_steps < args.val_full_steps

        init_tasks: list[tuple[int, str, str, np.ndarray, int, int]] = [
            (0, b, w, theta0, args.train_steps, args.start_offset_steps)
            for (b, w) in train_scenarios
        ]
        if use_val_slice:
            init_tasks.append(
                (1, VALIDATION_SCENARIO[0], VALIDATION_SCENARIO[1], theta0, args.val_slice_steps, args.start_offset_steps)
            )
        init_tasks.append(
            (2, VALIDATION_SCENARIO[0], VALIDATION_SCENARIO[1], theta0, args.val_full_steps, 0)
        )
        if prior_best_theta is not None:
            for (b, w) in train_scenarios:
                init_tasks.append((4, b, w, prior_best_theta, args.train_steps, args.start_offset_steps))
            if use_val_slice:
                init_tasks.append(
                    (3, VALIDATION_SCENARIO[0], VALIDATION_SCENARIO[1], prior_best_theta, args.val_slice_steps, args.start_offset_steps)
                )

        base_train_map: dict[str, float] = {}
        prior_train_map: dict[str, float] = {}
        base_val_slice: float | None = None
        prior_val_slice: float | None = None
        base_val_full: float = 0.0
        init_iter = pool_ctx.map(_eval_task, init_tasks) if pool_ctx is not None else (_eval_task(t) for t in init_tasks)
        for tag, scen_key, reward, _ in init_iter:
            if tag == 0:
                base_train_map[scen_key] = reward
            elif tag == 1:
                base_val_slice = reward
            elif tag == 2:
                base_val_full = reward
            elif tag == 3:
                prior_val_slice = reward
            elif tag == 4:
                prior_train_map[scen_key] = reward
        base_train_sum = float(sum(base_train_map.values()))

        print(f"  Zero-init train slice sum : {base_train_sum:.3f} {base_train_map}")
        if base_val_slice is not None:
            print(f"  Zero-init val slice ({args.val_slice_steps}) : {base_val_slice:.4f}")
        print(
            f"  Zero-init val FULL ({args.val_full_steps}) : {base_val_full:.4f} "
            f"(elapsed {time.time() - t0:.1f}s)",
            flush=True,
        )

        if prior_best_theta is not None and prior_best_val_full is not None and prior_best_val_full > base_val_full:
            best_theta = prior_best_theta.copy()
            best_val_full = prior_best_val_full
            best_val_slice = max(
                base_val_slice if base_val_slice is not None else base_val_full,
                prior_val_slice if prior_val_slice is not None else prior_best_val_full,
            )
            W1_b, b1_b, W2_b, b2_b = unpack_supervisor_weights(best_theta)
            best_b64 = encode_supervisor_weights_b64(W1_b, b1_b, W2_b, b2_b)
        else:
            best_theta = theta0.copy()
            best_val_full = base_val_full
            best_val_slice = base_val_slice if base_val_slice is not None else base_val_full
            best_b64 = save_checkpoint(
                args.out_npz,
                args.out_json,
                best_theta,
                best_val_full,
                base_val_full,
                extra={"generation": 0, "train_slice_rewards": base_train_map},
            )

        best_train_theta = start_theta.copy()
        if prior_best_theta is not None and len(prior_train_map) == len(base_train_map):
            parent_fit = compute_fitness(
                prior_train_map, base_train_map, prior_best_theta, theta0, args.l2_reg
            )
            print(
                f"  Resumed anchor train sum  : {sum(prior_train_map.values()):.3f} "
                f"(parent_fit={parent_fit:+.4f}) {prior_train_map}",
                flush=True,
            )
        else:
            parent_fit = 0.0
        best_train_fit = parent_fit

        # Initialize Phase 1 or Phase 2 optimizer
        in_phase1 = phase1_gens > 0
        frozen_prefix = start_theta[:N_FIRST_LAYER].copy()
        if in_phase1:
            cma = SeparableCMAES(
                mean0=start_theta[N_FIRST_LAYER:],
                sigma0=args.sigma0,
                scales0=build_phase1_readout_scales(),
                pop_size=args.pop_size,
                seed=args.seed,
            )
        else:
            cma = SeparableCMAES(
                mean0=start_theta,
                sigma0=args.sigma0,
                scales0=build_phase2_full_scales(),
                pop_size=args.pop_size,
                seed=args.seed,
            )

        for gen in range(1, args.generations + 1):
            if in_phase1 and gen == phase1_gens + 1:
                in_phase1 = False
                # Strictly select Phase 2 anchor from best_train_theta (never validation atlanta_2)
                # to prevent validation overfitting, and recompute exact parent_fit on train set.
                anchor = best_train_theta.copy()
                anchor_train_map = evaluate_population(
                    pool_ctx,
                    anchor[None, :],
                    train_scenarios,
                    max_sim_steps=args.train_steps,
                    start_offset_steps=args.start_offset_steps,
                )[0]
                parent_fit = compute_fitness(
                    anchor_train_map, base_train_map, anchor, theta0, args.l2_reg
                )
                best_train_fit = max(best_train_fit, parent_fit)
                print(
                    f"\n[Phase 2] Unlocking all {SUP_PARAM_COUNT} parameters (W1, b1, W2, b2) "
                    f"anchored at best_train_theta (train_sum={sum(anchor_train_map.values()):.3f}, "
                    f"parent_fit={parent_fit:+.4f})...",
                    flush=True,
                )
                cma = SeparableCMAES(
                    mean0=anchor,
                    sigma0=min(0.11, max(0.08, 0.5 * args.sigma0)),
                    scales0=build_phase2_full_scales(),
                    pop_size=args.pop_size,
                    seed=args.seed + 100,
                )

            gt0 = time.time()
            raw_ask = cma.ask()
            if in_phase1:
                prefix_tile = np.tile(frozen_prefix, (cma.pop_size, 1))
                candidates = np.hstack([prefix_tile, raw_ask])
            else:
                candidates = raw_ask

            pop_rewards = evaluate_population(
                pool_ctx,
                candidates,
                train_scenarios,
                max_sim_steps=args.train_steps,
                start_offset_steps=args.start_offset_steps,
            )

            fitnesses = np.array(
                [
                    compute_fitness(
                        pop_rewards[i],
                        base_train_map,
                        candidates[i],
                        theta0,
                        args.l2_reg,
                    )
                    for i in range(cma.pop_size)
                ],
                dtype=np.float64,
            )
            raw_sums = np.array(
                [sum(pop_rewards[i].values()) for i in range(cma.pop_size)],
                dtype=np.float64,
            )
            gen_best_idx = int(np.argmax(fitnesses))
            gen_best_theta = candidates[gen_best_idx].copy()
            if fitnesses[gen_best_idx] > best_train_fit:
                best_train_fit = float(fitnesses[gen_best_idx])
                best_train_theta = gen_best_theta.copy()

            moved = cma.tell(fitnesses, parent_fit=parent_fit)
            if moved:
                parent_fit = max(parent_fit, float(np.mean(fitnesses[np.argsort(-fitnesses)[: max(1, np.sum(fitnesses > parent_fit))]])))
            if in_phase1:
                mean_theta = np.concatenate([frozen_prefix, cma.mean.copy()])
            else:
                mean_theta = cma.mean.copy()

            val_candidates = np.vstack([mean_theta, gen_best_theta])
            run_full_now = (
                not use_val_slice
                or (args.full_val_every > 0 and gen % args.full_val_every == 0)
                or gen == phase1_gens
                or gen == args.generations
            )

            improved_slice = False
            val_slice_report = ""
            if use_val_slice:
                slice_res = evaluate_population(
                    pool_ctx,
                    val_candidates,
                    [VALIDATION_SCENARIO],
                    max_sim_steps=args.val_slice_steps,
                    start_offset_steps=args.start_offset_steps,
                )
                s_mean = slice_res[0][val_key]
                s_best = slice_res[1][val_key]
                val_slice_report = f"val_slice(mean={s_mean:.3f}, best={s_best:.3f}) "
                if max(s_mean, s_best) > best_val_slice:
                    best_val_slice = max(s_mean, s_best)
                    improved_slice = True

            full_report = ""
            if run_full_now or improved_slice:
                full_res = evaluate_population(
                    pool_ctx,
                    val_candidates,
                    [VALIDATION_SCENARIO],
                    max_sim_steps=args.val_full_steps,
                    start_offset_steps=0,
                )
                f_mean = full_res[0][val_key]
                f_best = full_res[1][val_key]
                full_report = f"VAL_{args.val_full_steps}(mean={f_mean:.3f}, best={f_best:.3f})"

                for idx_c, f_score in ((0, f_mean), (1, f_best)):
                    if f_score > best_val_full:
                        best_val_full = f_score
                        best_theta = val_candidates[idx_c].copy()
                        if idx_c == 1:
                            cand_train_rewards = pop_rewards[gen_best_idx]
                        else:
                            cand_train_rewards = evaluate_population(
                                pool_ctx,
                                best_theta[None, :],
                                train_scenarios,
                                max_sim_steps=args.train_steps,
                                start_offset_steps=args.start_offset_steps,
                            )[0]
                        best_b64 = save_checkpoint(
                            args.out_npz,
                            args.out_json,
                            best_theta,
                            best_val_full,
                            base_val_full,
                            extra={
                                "generation": gen,
                                "phase": 1 if in_phase1 else 2,
                                "source": "cma_mean" if idx_c == 0 else "gen_best",
                                "sigma": cma.sigma,
                                "train_best_rewards": cand_train_rewards,
                            },
                        )
                        full_report += f" [NEW BEST: {best_val_full:.4f}!]"

            phase_tag = "P1-68d" if in_phase1 else "P2-276d"
            dt = time.time() - gt0
            print(
                f"[Gen {gen:02d}/{args.generations:02d} {phase_tag}] "
                f"fit(max={fitnesses[gen_best_idx]:+.4f}, mean={np.mean(fitnesses):+.4f}) "
                f"train_sum(best={raw_sums[gen_best_idx]:.2f}/{base_train_sum:.2f}) "
                f"sigma={cma.sigma:.3f} "
                f"{val_slice_report}{full_report} ({dt:.1f}s)",
                flush=True,
            )

    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    total_dt = time.time() - t_start
    print("\n" + "=" * 78)
    print("TRAINING COMPLETE")
    print("=" * 78)
    print(f"Total elapsed time         : {total_dt:.1f}s")
    print(f"Baseline val reward        : {base_val_full:.4f}")
    print(f"Best val reward            : {best_val_full:.4f} (delta={best_val_full - base_val_full:+.4f})")
    print(f"Saved .npz weights         : {args.out_npz}")
    print(f"Saved checkpoint JSON      : {args.out_json}")
    print("\nSUPERVISOR_WEIGHTS_B64:")
    print(best_b64, flush=True)


if __name__ == "__main__":
    main()
