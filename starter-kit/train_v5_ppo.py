#!/usr/bin/env python3
"""Multiprocess Asymmetric Per-AHU Residual PPO Trainer (`train_v5_ppo.py`).

Resource-locked for Windows 10 gaming safety (Valorant / FC Online) and seamless
portability across `--gaming-mode` (3 envs, `< 2.8 GB` total RAM, `0% GPU`,
`IDLE_PRIORITY_CLASS`, CPU Affinity `[8, 9, 10, 11]`), `--overnight-mode` (8 envs),
and Linux / Kaggle 4-core CPU background sessions.
"""

from __future__ import annotations

import os

# CRITICAL: Force single-threaded BLAS/OpenMP/Numba BEFORE importing NumPy or PyTorch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v5 import (  # noqa: E402
    AHU_OBS_DIM,
    GLOBAL_ACT_DIM,
    GLOBAL_OBS_DIM,
    HIDDEN_DIM,
    PER_AHU_ACT_DIM,
    create_zero_init_actor_weights,
)
from v5_data_pool import V5DataPool  # noqa: E402
from v5_rl_env import (  # noqa: E402
    PRIV_AHU_DIM,
    PRIV_GLOBAL_DIM,
    V5SubprocVecEnv,
    apply_process_resource_limits,
)

# Prevent Windows `spawn` (`__name__ == "__mp_main__"`) from importing PyTorch inside env workers!
if __name__ != "__mp_main__":
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
else:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


class RunningMeanStd:
    """Welford online Running Mean/Std for value-target normalization (checkpointable)."""

    def __init__(self, eps: float = 1e-4) -> None:
        self.mean: float = 0.0
        self.var: float = 1.0
        self.count: float = eps

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return
        batch_mean = float(np.mean(arr))
        batch_var = float(np.var(arr))
        batch_count = float(arr.size)

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = max(1e-6, m2 / tot_count)
        self.count = tot_count

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-6))

    def state_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.mean = float(state.get("mean", 0.0))
        self.var = max(1e-6, float(state.get("var", 1.0)))
        self.count = max(1e-4, float(state.get("count", 1e-4)))


class V5ActorCritic(nn.Module if nn is not None else object):
    """Shared Per-AHU Actor (`64-64` LN+Tanh, Zero-Init heads) + Asymmetric DeepSets Critic."""

    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM,
        critic_dim: int = 96,
        init_std: float = 0.16,
        ema_alpha: float = 0.35,
        init_seed: int = 42,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.critic_dim = int(critic_dim)
        self.ema_alpha = float(ema_alpha)

        in_ahu = AHU_OBS_DIM + GLOBAL_OBS_DIM  # 44
        in_glob = GLOBAL_OBS_DIM + 2 * hidden_dim  # 152

        # --- Actor Network (100% architecture parity with `HybridV5Policy.forward_actor_numpy`) ---
        self.enc_fc1 = nn.Linear(in_ahu, hidden_dim)
        self.enc_ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.enc_fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.enc_ln2 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.ahu_head = nn.Linear(2 * hidden_dim, PER_AHU_ACT_DIM)

        self.glob_fc1 = nn.Linear(in_glob, hidden_dim)
        self.glob_ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.glob_head = nn.Linear(hidden_dim, GLOBAL_ACT_DIM)

        init_log_std = math.log(max(1e-3, float(init_std)))
        self.ahu_log_std = nn.Parameter(torch.full((PER_AHU_ACT_DIM,), init_log_std, dtype=torch.float32))
        self.glob_log_std = nn.Parameter(torch.full((GLOBAL_ACT_DIM,), init_log_std, dtype=torch.float32))

        # Initialize Actor from deterministic NumPy factory so Zero-Init matches 100%
        self.load_from_numpy_actor_weights(create_zero_init_actor_weights(seed=init_seed, hidden_dim=hidden_dim))

        # --- Asymmetric Privileged DeepSets Critic (used ONLY during training) ---
        c_in_ahu = AHU_OBS_DIM + PRIV_AHU_DIM + GLOBAL_OBS_DIM + PRIV_GLOBAL_DIM  # 20 + 4 + 24 + 6 = 54
        c_in_glob = GLOBAL_OBS_DIM + PRIV_GLOBAL_DIM + 2 * critic_dim  # 30 + 192 = 222

        self.c_enc1 = nn.Linear(c_in_ahu, critic_dim)
        self.c_ln1 = nn.LayerNorm(critic_dim, eps=1e-5)
        self.c_enc2 = nn.Linear(critic_dim, critic_dim)
        self.c_ln2 = nn.LayerNorm(critic_dim, eps=1e-5)

        self.c_glob1 = nn.Linear(c_in_glob, critic_dim)
        self.c_glob_ln1 = nn.LayerNorm(critic_dim, eps=1e-5)
        self.c_head = nn.Linear(critic_dim, 1)

        for m in (self.c_enc1, self.c_enc2, self.c_glob1):
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.c_head.weight, gain=0.5)
        nn.init.zeros_(self.c_head.bias)

    def actor_parameters(self) -> list[nn.Parameter]:
        return [
            *self.enc_fc1.parameters(),
            *self.enc_ln1.parameters(),
            *self.enc_fc2.parameters(),
            *self.enc_ln2.parameters(),
            *self.ahu_head.parameters(),
            *self.glob_fc1.parameters(),
            *self.glob_ln1.parameters(),
            *self.glob_head.parameters(),
            self.ahu_log_std,
            self.glob_log_std,
        ]

    def critic_parameters(self) -> list[nn.Parameter]:
        return [
            *self.c_enc1.parameters(),
            *self.c_ln1.parameters(),
            *self.c_enc2.parameters(),
            *self.c_ln2.parameters(),
            *self.c_glob1.parameters(),
            *self.c_glob_ln1.parameters(),
            *self.c_head.parameters(),
        ]

    def load_from_numpy_actor_weights(self, w: dict[str, np.ndarray]) -> None:
        with torch.no_grad():
            self.enc_fc1.weight.copy_(torch.from_numpy(w["enc_w1"].T))
            self.enc_fc1.bias.copy_(torch.from_numpy(w["enc_b1"]))
            self.enc_ln1.weight.copy_(torch.from_numpy(w["enc_ln1_w"]))
            self.enc_ln1.bias.copy_(torch.from_numpy(w["enc_ln1_b"]))

            self.enc_fc2.weight.copy_(torch.from_numpy(w["enc_w2"].T))
            self.enc_fc2.bias.copy_(torch.from_numpy(w["enc_b2"]))
            self.enc_ln2.weight.copy_(torch.from_numpy(w["enc_ln2_w"]))
            self.enc_ln2.bias.copy_(torch.from_numpy(w["enc_ln2_b"]))

            self.ahu_head.weight.copy_(torch.from_numpy(w["ahu_head_w"].T))
            self.ahu_head.bias.copy_(torch.from_numpy(w["ahu_head_b"]))

            self.glob_fc1.weight.copy_(torch.from_numpy(w["glob_w1"].T))
            self.glob_fc1.bias.copy_(torch.from_numpy(w["glob_b1"]))
            self.glob_ln1.weight.copy_(torch.from_numpy(w["glob_ln1_w"]))
            self.glob_ln1.bias.copy_(torch.from_numpy(w["glob_ln1_b"]))

            self.glob_head.weight.copy_(torch.from_numpy(w["glob_head_w"].T))
            self.glob_head.bias.copy_(torch.from_numpy(w["glob_head_b"]))
            if "ema_alpha" in w:
                self.ema_alpha = float(np.asarray(w["ema_alpha"]).reshape(-1)[0])

    def export_numpy_actor_weights(self) -> dict[str, np.ndarray]:
        """Export pure-NumPy float32 weight dictionary for `HybridV5Policy` / `.npz`."""
        with torch.no_grad():
            return {
                "enc_w1": self.enc_fc1.weight.detach().cpu().numpy().T.astype(np.float32).copy(),
                "enc_b1": self.enc_fc1.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "enc_ln1_w": self.enc_ln1.weight.detach().cpu().numpy().astype(np.float32).copy(),
                "enc_ln1_b": self.enc_ln1.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "enc_w2": self.enc_fc2.weight.detach().cpu().numpy().T.astype(np.float32).copy(),
                "enc_b2": self.enc_fc2.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "enc_ln2_w": self.enc_ln2.weight.detach().cpu().numpy().astype(np.float32).copy(),
                "enc_ln2_b": self.enc_ln2.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "ahu_head_w": self.ahu_head.weight.detach().cpu().numpy().T.astype(np.float32).copy(),
                "ahu_head_b": self.ahu_head.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "glob_w1": self.glob_fc1.weight.detach().cpu().numpy().T.astype(np.float32).copy(),
                "glob_b1": self.glob_fc1.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "glob_ln1_w": self.glob_ln1.weight.detach().cpu().numpy().astype(np.float32).copy(),
                "glob_ln1_b": self.glob_ln1.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "glob_head_w": self.glob_head.weight.detach().cpu().numpy().T.astype(np.float32).copy(),
                "glob_head_b": self.glob_head.bias.detach().cpu().numpy().astype(np.float32).copy(),
                "ema_alpha": np.array([self.ema_alpha], dtype=np.float32),
            }

    def forward_actor(
        self,
        global_obs: torch.Tensor,
        ahu_obs: torch.Tensor,
        ahu_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Masked variable-`K` batched forward pass returning `(mu_ahu [B, K_max, 4], mu_glob [B, 3])`."""
        bsz, k_max, _ = ahu_obs.shape
        mask_f = ahu_mask.unsqueeze(-1).to(dtype=ahu_obs.dtype)  # (B, K_max, 1)
        k_counts = mask_f.sum(dim=1).clamp_min(1.0)              # (B, 1)

        g_rep = global_obs.unsqueeze(1).expand(bsz, k_max, GLOBAL_OBS_DIM)
        x_ahu = torch.cat([ahu_obs, g_rep], dim=-1)  # (B, K_max, 44)

        h1 = torch.tanh(self.enc_ln1(self.enc_fc1(x_ahu)))
        h2 = torch.tanh(self.enc_ln2(self.enc_fc2(h1)))

        pool_mean = (h2 * mask_f).sum(dim=1) / k_counts  # (B, 64)
        h2_masked_for_max = h2.masked_fill(~ahu_mask.unsqueeze(-1), -1e9)
        pool_max = h2_masked_for_max.max(dim=1).values   # (B, 64)

        ahu_in = torch.cat([h2, pool_mean.unsqueeze(1).expand(bsz, k_max, self.hidden_dim)], dim=-1)
        mu_ahu = torch.clamp(self.ahu_head(ahu_in), -10.0, 10.0) * mask_f

        glob_in = torch.cat([global_obs, pool_mean, pool_max], dim=-1)
        g1 = torch.tanh(self.glob_ln1(self.glob_fc1(glob_in)))
        mu_glob = torch.clamp(self.glob_head(g1), -10.0, 10.0)
        return mu_ahu, mu_glob

    def forward_critic(
        self,
        global_obs: torch.Tensor,
        ahu_obs: torch.Tensor,
        priv_global: torch.Tensor,
        priv_ahu: torch.Tensor,
        ahu_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Masked DeepSets Asymmetric Critic returning normalized value `(B,)`."""
        bsz, k_max, _ = ahu_obs.shape
        mask_f = ahu_mask.unsqueeze(-1).to(dtype=ahu_obs.dtype)
        k_counts = mask_f.sum(dim=1).clamp_min(1.0)

        gp_cat = torch.cat([global_obs, priv_global], dim=-1)  # (B, 30)
        gp_rep = gp_cat.unsqueeze(1).expand(bsz, k_max, GLOBAL_OBS_DIM + PRIV_GLOBAL_DIM)
        x_c = torch.cat([ahu_obs, priv_ahu, gp_rep], dim=-1)   # (B, K_max, 54)

        c1 = torch.tanh(self.c_ln1(self.c_enc1(x_c)))
        c2 = torch.tanh(self.c_ln2(self.c_enc2(c1)))

        c_mean = (c2 * mask_f).sum(dim=1) / k_counts
        c_max = c2.masked_fill(~ahu_mask.unsqueeze(-1), -1e9).max(dim=1).values

        cg_in = torch.cat([gp_cat, c_mean, c_max], dim=-1)
        cg1 = torch.tanh(self.c_glob_ln1(self.c_glob1(cg_in)))
        return self.c_head(cg1).squeeze(-1)

    def evaluate_actions(
        self,
        global_obs: torch.Tensor,
        ahu_obs: torch.Tensor,
        ahu_mask: torch.Tensor,
        z_ahu: torch.Tensor,
        z_glob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `K`-normalized joint log-prob, entropy, and zero-anchor penalty.

        Dividing per-AHU log-probs by `K` keeps effective action dimensionality
        identically `4 + 3 = 7` across 3-AHU (30z) and 14-AHU (135z) buildings!
        """
        mu_ahu, mu_glob = self.forward_actor(global_obs, ahu_obs, ahu_mask)
        ahu_log_std = torch.clamp(self.ahu_log_std, -3.2, -0.5)
        glob_log_std = torch.clamp(self.glob_log_std, -3.2, -0.5)
        ahu_std = torch.exp(ahu_log_std)
        glob_std = torch.exp(glob_log_std)

        mask_f = ahu_mask.to(dtype=ahu_obs.dtype)  # (B, K_max)
        k_counts = mask_f.sum(dim=1).clamp_min(1.0)

        # Gaussian log-prob per element
        var_ahu = ahu_std ** 2
        logp_ahu_elem = -0.5 * (((z_ahu - mu_ahu) ** 2) / var_ahu + 2.0 * ahu_log_std + math.log(2.0 * math.pi))
        logp_ahu_per_k = logp_ahu_elem.sum(dim=-1) * mask_f  # (B, K_max)
        logp_ahu_norm = logp_ahu_per_k.sum(dim=1) / k_counts  # (B,) -> 4 effective dims

        var_glob = glob_std ** 2
        logp_glob_elem = -0.5 * (((z_glob - mu_glob) ** 2) / var_glob + 2.0 * glob_log_std + math.log(2.0 * math.pi))
        logp_glob = logp_glob_elem.sum(dim=-1)  # (B,) -> 3 effective dims

        joint_logp = logp_ahu_norm + logp_glob  # 7 effective dims regardless of K!

        ent_ahu = 0.5 * (1.0 + math.log(2.0 * math.pi) + 2.0 * ahu_log_std).sum()
        ent_glob = 0.5 * (1.0 + math.log(2.0 * math.pi) + 2.0 * glob_log_std).sum()
        joint_entropy = (ent_ahu + ent_glob).expand_as(joint_logp)

        ahu_l2 = ((mu_ahu ** 2).mean(dim=-1) * mask_f).sum(dim=1) / k_counts
        glob_l2 = (mu_glob ** 2).mean(dim=-1)
        zero_anchor_l2 = 0.5 * (ahu_l2 + glob_l2)

        return joint_logp, joint_entropy, zero_anchor_l2


def _pad_obs_batch(
    obs_list: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a list of variable-`K` observation dicts into compact padded tensors."""
    bsz = len(obs_list)
    k_max = max(int(o["num_ahus"]) for o in obs_list)

    g_np = np.zeros((bsz, GLOBAL_OBS_DIM), dtype=np.float32)
    a_np = np.zeros((bsz, k_max, AHU_OBS_DIM), dtype=np.float32)
    pg_np = np.zeros((bsz, PRIV_GLOBAL_DIM), dtype=np.float32)
    pa_np = np.zeros((bsz, k_max, PRIV_AHU_DIM), dtype=np.float32)
    m_np = np.zeros((bsz, k_max), dtype=bool)

    for i, o in enumerate(obs_list):
        k = int(o["num_ahus"])
        g_np[i] = o["global_obs"]
        a_np[i, :k] = o["ahu_obs"]
        pg_np[i] = o["priv_global"]
        pa_np[i, :k] = o["priv_ahu"]
        m_np[i, :k] = True

    return (
        torch.from_numpy(g_np).to(device),
        torch.from_numpy(a_np).to(device),
        torch.from_numpy(pg_np).to(device),
        torch.from_numpy(pa_np).to(device),
        torch.from_numpy(m_np).to(device),
    )


def measure_tree_ram_mb(worker_pids: list[int]) -> tuple[float, float, list[float]]:
    """Measure RSS (MB) of ONLY `os.getpid()` and our own spawned `worker_pids` (anti-cheat safe)."""
    main_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    w_rss: list[float] = []
    for pid in worker_pids:
        try:
            w_rss.append(psutil.Process(pid).memory_info().rss / (1024.0 * 1024.0))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return main_rss + sum(w_rss), main_rss, w_rss


def get_or_compute_v4_core_baseline(
    vec_env: V5SubprocVecEnv,
    pool: V5DataPool,
    eval_steps: int,
    cache_dir: Path,
) -> dict[str, Any]:
    """Compute (or load SHA256-verified cache of) `V4-Core` on the 8 OOD validation scenarios."""
    v4_src = (PROJECT_ROOT / "my_policy_v4.py").read_bytes()
    v4_hash = hashlib.sha256(v4_src).hexdigest()[:16]
    cache_file = cache_dir / f"v4_core_val8_{eval_steps}_{v4_hash}.json"
    if cache_file.exists():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("steps") == eval_steps and len(cached.get("per_scenario", {})) == len(pool.val_scenarios):
                return cached
        except Exception:
            pass

    # Also check SHA256-verified repo benchmark reports (`v4_ablation_2880_report.json` / `v4_full_8640_report.json`)
    for rep_name in ("v4_ablation_2880_report.json", "v4_full_8640_report.json"):
        rep_path = PROJECT_ROOT / rep_name
        if rep_path.exists():
            try:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                v4_map = rep.get("results", {}).get("v4_core", {})
                if int(rep.get("steps", -1)) == int(eval_steps) and len(v4_map) >= len(pool.val_scenarios):
                    hashes_ok = all(
                        v4_map.get(sc.scenario_id, {}).get("source_hash") == v4_hash
                        and float(v4_map.get(sc.scenario_id, {}).get("occ_norm", -1.0)) == 0.0
                        for sc in pool.val_scenarios
                    )
                    if hashes_ok:
                        per_sc = {sc.scenario_id: float(v4_map[sc.scenario_id]["kaggle_per_step"]) for sc in pool.val_scenarios}
                        payload = {
                            "policy": "v4_core",
                            "v4_hash": v4_hash,
                            "steps": eval_steps,
                            "elapsed_s": 0.0,
                            "mean_kaggle_per_step": float(np.mean(list(per_sc.values()))),
                            "guarded_steps": sum(int(v4_map[sc.scenario_id].get("guarded_steps", 0)) for sc in pool.val_scenarios),
                            "per_scenario": per_sc,
                        }
                        cache_dir.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                        return payload
            except Exception:
                pass

    t0 = time.time()
    rows = vec_env.evaluate_scenarios(
        pool.val_scenarios,
        num_steps=eval_steps,
        actor_weights_dict=None,
        occ_norm=0.0,
        compare_v4_core=True,
    )
    mean_kps = float(np.mean([r["kaggle_per_step"] for r in rows]))
    payload = {
        "policy": "v4_core",
        "v4_hash": v4_hash,
        "steps": eval_steps,
        "elapsed_s": round(time.time() - t0, 2),
        "mean_kaggle_per_step": mean_kps,
        "guarded_steps": sum(int(r["guarded_steps"]) for r in rows),
        "per_scenario": {r["scenario_id"]: r["kaggle_per_step"] for r in rows},
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def atomic_save_torch(obj: dict[str, Any], target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train V5 Asymmetric Per-AHU Residual PPO on V4-Core.")
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--gaming-mode",
        action="store_true",
        help="Valorant/FIFA-safe mode: 3 envs, IDLE_PRIORITY_CLASS, CPU affinity [8..11], 0%% GPU, <2.8 GB RAM.",
    )
    mode_grp.add_argument(
        "--overnight-mode",
        action="store_true",
        help="High-throughput overnight mode: default 8 envs, BELOW_NORMAL_PRIORITY_CLASS.",
    )

    p.add_argument("--pool", choices=("ood", "full_all"), default="ood", help="Training scenario pool.")
    p.add_argument("--procedural-count", type=int, default=28, help="Number of procedural buildings in pool.")
    p.add_argument("--num-envs", type=int, default=None, help="Worker processes (default: 3 gaming, 8 overnight, 4 standard).")
    p.add_argument("--rollout-steps", type=int, default=None, help="Steps per worker per PPO update (default: 512 gaming, 768 overnight).")
    p.add_argument("--total-updates", type=int, default=160, help="Total PPO updates to run.")
    p.add_argument("--prewarm-updates", type=int, default=4, help="Critic-only pre-warming updates (0 Actor gradient).")
    p.add_argument("--ppo-epochs", type=int, default=4, help="PPO epochs per update.")
    p.add_argument("--minibatch-size", type=int, default=256, help="Minibatch size for PPO updates.")

    p.add_argument("--gamma", type=float, default=0.992, help="Discount factor.")
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda.")
    p.add_argument("--clip-coef", type=float, default=0.15, help="PPO surrogate clipping epsilon.")
    p.add_argument("--actor-lr", type=float, default=1.0e-4, help="Actor learning rate.")
    p.add_argument("--critic-lr", type=float, default=8.0e-4, help="Critic learning rate.")
    p.add_argument("--ent-coef", type=float, default=0.001, help="Entropy bonus coefficient.")
    p.add_argument("--zero-anchor-coef", type=float, default=0.035, help="Initial L2 anchor toward V4-Core zero action.")
    p.add_argument("--target-kl", type=float, default=0.015, help="KL early-stopping threshold.")
    p.add_argument("--init-std", type=float, default=0.10, help="Initial exploration std in pre-tanh space.")
    p.add_argument("--ema-alpha", type=float, default=0.35, help="EMA action smoothing factor in (0, 1].")
    p.add_argument("--reward-scale", type=float, default=100.0, help="Constant scale factor on raw simulator rewards.")

    p.add_argument("--eval-every", type=int, default=10, help="Run 8-scenario OOD validation every N updates (0 disables mid-run eval).")
    p.add_argument("--eval-steps", type=int, default=2880, help="Steps per validation scenario (default: 2880 = 10 days).")
    p.add_argument("--max-hours", type=float, default=0.0, help="Optional wall-clock budget in hours (e.g. 10.6 on Kaggle; 0 = unlimited).")
    p.add_argument("--checkpoint-dir", type=Path, default=PROJECT_ROOT / "checkpoints_v5", help="Directory for checkpoints & logs.")
    p.add_argument("--best-weights-out", type=Path, default=PROJECT_ROOT / "best_v5_weights.npz", help="Output path for best NumPy Actor weights.")
    p.add_argument("--resume", type=str, default=None, help="Path to checkpoint `.pt` or 'auto' for `<checkpoint-dir>/latest_checkpoint.pt`.")
    p.add_argument("--device", type=str, default="cpu", help="Torch device (strictly defaults to 'cpu' for 0%% GPU usage).")
    p.add_argument("--seed", type=int, default=2026, help="Master RNG seed.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # Enforce strict CPU device in gaming-mode (and default everywhere) for 0% GPU / 0 MB VRAM
    if args.gaming_mode and args.device != "cpu":
        print("[GAMING-MODE] Forcing --device cpu to guarantee 0% GPU / 0 MB VRAM usage.")
        args.device = "cpu"
    device = torch.device(args.device)

    if args.num_envs is None:
        args.num_envs = 3 if args.gaming_mode else (8 if args.overnight_mode else min(4, os.cpu_count() or 4))
    if args.gaming_mode and args.num_envs > 4:
        print(
            f"[WARNING] --gaming-mode requested with --num-envs={args.num_envs} (> 4)! "
            "Recommended `--num-envs 3` to keep total RAM < 2.8 GB alongside Valorant / FIFA."
        )
    if args.rollout_steps is None:
        args.rollout_steps = 512 if args.gaming_mode else 768

    # Apply OS priority + CPU affinity on Main process immediately
    main_res = apply_process_resource_limits(
        gaming_mode=args.gaming_mode,
        overnight_mode=args.overnight_mode,
    )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    ckpt_dir: Path = args.checkpoint_dir.resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt_path = ckpt_dir / "latest_checkpoint.pt"
    best_ckpt_path = ckpt_dir / "best_checkpoint.pt"
    best_npz_path = args.best_weights_out.resolve()
    history_jsonl_path = ckpt_dir / "train_history.jsonl"

    print("=" * 96)
    print(
        f"V5 ASYMMETRIC PER-AHU RESIDUAL PPO | pool={args.pool} | envs={args.num_envs} | "
        f"rollout={args.rollout_steps}/env | device={device}"
    )
    print(
        f"Main PID={main_res['pid']} | Priority={main_res['priority_name']} ({main_res['priority_hex']}) | "
        f"Affinity={main_res['cpu_affinity']} | Torch threads={torch.get_num_threads()} | CUDA used=False"
    )
    print("=" * 96)

    pool = V5DataPool(pool_mode=args.pool, procedural_count=args.procedural_count)
    pool_info = pool.summary_dict()
    print(
        f"[DATA POOL] mode={pool_info['pool_mode']} | train={pool_info['train_total_count']} "
        f"({pool_info['train_shipped_count']} shipped + {pool_info['train_procedural_count']} procedural) | "
        f"val={pool_info['val_count']} (overlap={pool_info['val_overlap_in_ood']}) | "
        f"zones={pool_info['zone_range']} | U={pool_info['facade_u_range']} | stations={pool_info['stations_distribution']}"
    )

    model = V5ActorCritic(
        hidden_dim=HIDDEN_DIM,
        critic_dim=96,
        init_std=args.init_std,
        ema_alpha=args.ema_alpha,
        init_seed=args.seed,
    ).to(device)

    actor_opt = torch.optim.Adam(model.actor_parameters(), lr=args.actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(model.critic_parameters(), lr=args.critic_lr, eps=1e-5)
    ret_rms = RunningMeanStd()

    start_update = 1
    total_env_steps = 0
    best_val_kps = float("inf")

    # Save initial Zero-Init weights if no `best_v5_weights.npz` exists yet
    if not best_npz_path.exists():
        np.savez_compressed(best_npz_path, **model.export_numpy_actor_weights())

    # Resume handling (supports seamless switching between --gaming-mode, --overnight-mode, and Kaggle!)
    resume_target: Path | None = None
    if args.resume:
        if args.resume.lower() == "auto":
            if latest_ckpt_path.exists():
                resume_target = latest_ckpt_path
        else:
            cand = Path(args.resume)
            if cand.exists():
                resume_target = cand

    if resume_target is not None:
        ckpt = torch.load(resume_target, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        actor_opt.load_state_dict(ckpt["actor_opt_state_dict"])
        critic_opt.load_state_dict(ckpt["critic_opt_state_dict"])
        ret_rms.load_state_dict(ckpt["ret_rms"])
        start_update = int(ckpt.get("update", 0)) + 1
        total_env_steps = int(ckpt.get("total_env_steps", 0))
        best_val_kps = float(ckpt.get("best_val_kps", float("inf")))
        print(
            f"[RESUME] Loaded {resume_target} -> resuming at update {start_update} "
            f"(total_env_steps={total_env_steps:,}, best_val_kps={best_val_kps:.6f})"
        )

    # Graceful Ctrl+C / SIGTERM handler
    stop_requested = False

    def _handle_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[SIGNAL {signum}] Stop requested! Saving clean checkpoint and shutting down workers...")

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    vec_env = V5SubprocVecEnv(
        num_envs=args.num_envs,
        gaming_mode=args.gaming_mode,
        overnight_mode=args.overnight_mode,
        ema_alpha=model.ema_alpha,
    )

    def _save_checkpoint(upd: int, tag_path: Path) -> None:
        atomic_save_torch(
            {
                "update": upd,
                "total_env_steps": total_env_steps,
                "best_val_kps": best_val_kps,
                "pool_mode": args.pool,
                "model_state_dict": model.state_dict(),
                "actor_opt_state_dict": actor_opt.state_dict(),
                "critic_opt_state_dict": critic_opt.state_dict(),
                "ret_rms": ret_rms.state_dict(),
                "actor_numpy_weights": model.export_numpy_actor_weights(),
            },
            tag_path,
        )

    last_completed_update = start_update - 1
    peak_ram_mb = 0.0
    train_start_wall = time.time()

    try:
        w_infos = vec_env.ping_workers_info()
        for wi in w_infos:
            print(
                f"  Worker #{wi['worker_id']} PID={wi['pid']} | Priority={wi['priority_name']} ({wi['priority_hex']}) | "
                f"Affinity={wi['cpu_affinity']} | TorchImported={wi['torch_imported']} | BootRSS={wi['rss_mb']:.1f} MB"
            )

        # Compute or load exact V4-Core 8-scenario validation reference
        v4_ref = get_or_compute_v4_core_baseline(
            vec_env=vec_env,
            pool=pool,
            eval_steps=args.eval_steps,
            cache_dir=ckpt_dir,
        )
        v4_core_kps = float(v4_ref["mean_kaggle_per_step"])
        if best_val_kps == float("inf"):
            best_val_kps = v4_core_kps
        print(
            f"[V4-CORE BENCHMARK @ {args.eval_steps} steps] mean_kaggle_per_step = {v4_core_kps:.6f} "
            f"(guarded={v4_ref['guarded_steps']})"
        )

        # Initial environment resets across all workers
        init_specs = [pool.sample_rollout_spec(rng) for _ in range(args.num_envs)]
        cur_obs = vec_env.reset_all(init_specs)

        tot_ram, main_ram, work_rams = measure_tree_ram_mb(vec_env.worker_pids)
        peak_ram_mb = max(peak_ram_mb, tot_ram)
        print(
            f"[RAM CHECK AFTER LIVE LOAD] Total={tot_ram:.1f} MB ({tot_ram/1024.0:.2f} GB) | "
            f"Main={main_ram:.1f} MB | Workers={[round(x, 1) for x in work_rams]} MB"
        )

        T = int(args.rollout_steps)
        N = int(args.num_envs)

        for upd in range(start_update, args.total_updates + 1):
            if stop_requested:
                break
            if float(args.max_hours) > 0.0 and (time.time() - train_start_wall) >= float(args.max_hours) * 3600.0:
                print(
                    f"[TIME BUDGET] Reached --max-hours={args.max_hours:.2f}h at update {upd}; "
                    "stopping cleanly to preserve checkpoints and weights."
                )
                break

            t_upd0 = time.time()
            is_prewarm = upd <= int(args.prewarm_updates)

            # Compact rollout storage (lists of small float32 arrays -> < 12 MB RAM even for K=14!)
            buf_obs: list[list[dict[str, Any]]] = []
            buf_z_ahu: list[list[np.ndarray]] = []
            buf_z_glob: list[np.ndarray] = []
            buf_logp = np.zeros((T, N), dtype=np.float32)
            buf_val = np.zeros((T, N), dtype=np.float32)
            buf_rew = np.zeros((T, N), dtype=np.float32)
            buf_done = np.zeros((T, N), dtype=np.float32)
            buf_trunc_boot = np.zeros((T, N), dtype=np.float32)

            ep_kps_finished: list[float] = []
            guarded_total = 0

            for t in range(T):
                if stop_requested:
                    break

                g_t, a_t, pg_t, pa_t, m_t = _pad_obs_batch(cur_obs, device)
                with torch.no_grad():
                    v_norm = model.forward_critic(g_t, a_t, pg_t, pa_t, m_t)
                    v_unnorm = v_norm.cpu().numpy() * ret_rms.std + ret_rms.mean

                    if is_prewarm:
                        # Critic Pre-warming: run exact deterministic V4-Core (0 modulation) so Critic learns true V4-Core V(s)!
                        k_max_t = a_t.shape[1]
                        z_ahu_t = torch.zeros((N, k_max_t, PER_AHU_ACT_DIM), dtype=torch.float32, device=device)
                        z_glob_t = torch.zeros((N, GLOBAL_ACT_DIM), dtype=torch.float32, device=device)
                        logp_t = torch.zeros(N, dtype=torch.float32, device=device)
                    else:
                        mu_ahu, mu_glob = model.forward_actor(g_t, a_t, m_t)
                        ahu_std = torch.exp(torch.clamp(model.ahu_log_std, -3.2, -0.5))
                        glob_std = torch.exp(torch.clamp(model.glob_log_std, -3.2, -0.5))
                        z_ahu_t = mu_ahu + torch.randn_like(mu_ahu) * ahu_std
                        z_glob_t = mu_glob + torch.randn_like(mu_glob) * glob_std
                        logp_t, _, _ = model.evaluate_actions(g_t, a_t, m_t, z_ahu_t, z_glob_t)

                u_ahu_np = np.tanh(z_ahu_t.cpu().numpy())
                u_glob_np = np.tanh(z_glob_t.cpu().numpy())
                z_ahu_np = z_ahu_t.cpu().numpy()
                z_glob_np = z_glob_t.cpu().numpy()

                env_actions: list[tuple[np.ndarray, np.ndarray]] = []
                step_z_ahu_list: list[np.ndarray] = []
                for i in range(N):
                    ki = int(cur_obs[i]["num_ahus"])
                    env_actions.append((u_ahu_np[i, :ki], u_glob_np[i]))
                    step_z_ahu_list.append(z_ahu_np[i, :ki].astype(np.float32))

                step_results = vec_env.step_all(env_actions)

                buf_obs.append(cur_obs)
                buf_z_ahu.append(step_z_ahu_list)
                buf_z_glob.append(z_glob_np.astype(np.float32))
                buf_logp[t] = logp_t.cpu().numpy()
                buf_val[t] = v_unnorm

                next_obs_list: list[dict[str, Any]] = []
                trunc_indices: list[int] = []
                trunc_obs_batch: list[dict[str, Any]] = []

                for i, (n_obs, raw_r, term, trunc, info) in enumerate(step_results):
                    buf_rew[t, i] = float(raw_r) * float(args.reward_scale)
                    guarded_total += int(info.get("guarded_steps", 0))
                    if term or trunc:
                        buf_done[t, i] = 1.0
                        ep_kps_finished.append(float(info["kaggle_per_step"]))
                        if trunc and not term:
                            trunc_indices.append(i)
                            trunc_obs_batch.append(n_obs)
                        # Sample fresh building/window slice immediately (`del env` + `gc.collect()` inside worker)
                        fresh_obs = vec_env.reset_one(i, pool.sample_rollout_spec(rng))
                        next_obs_list.append(fresh_obs)
                    else:
                        next_obs_list.append(n_obs)

                # Exact GAE bootstrap on time-limit truncated sub-windows (crucial for 4-7 day window slicing!)
                if trunc_obs_batch:
                    tg, ta, tpg, tpa, tm = _pad_obs_batch(trunc_obs_batch, device)
                    with torch.no_grad():
                        tv_norm = model.forward_critic(tg, ta, tpg, tpa, tm).cpu().numpy()
                        tv_unnorm = tv_norm * ret_rms.std + ret_rms.mean
                    for idx_in_batch, env_i in enumerate(trunc_indices):
                        buf_trunc_boot[t, env_i] = float(tv_unnorm[idx_in_batch])

                cur_obs = next_obs_list
                total_env_steps += N

            if stop_requested or len(buf_obs) < T:
                break

            # Bootstrap value at step T
            g_last, a_last, pg_last, pa_last, m_last = _pad_obs_batch(cur_obs, device)
            with torch.no_grad():
                next_v_norm = model.forward_critic(g_last, a_last, pg_last, pa_last, m_last).cpu().numpy()
                next_val = next_v_norm * ret_rms.std + ret_rms.mean

            # Compute GAE(gamma=0.992, lambda=0.95) with exact truncation bootstrapping
            advantages = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            gamma = float(args.gamma)
            gae_lam = float(args.gae_lambda)

            for t in reversed(range(T)):
                non_done = 1.0 - buf_done[t]
                next_v_t = next_val if t == T - 1 else buf_val[t + 1]
                # If truncated at t, add gamma * V(s_{t+1}^{terminal_slice}) while resetting GAE trace across episode reset
                eff_rew = buf_rew[t] + gamma * buf_trunc_boot[t]
                delta = eff_rew + gamma * next_v_t * non_done - buf_val[t]
                last_gae = delta + gamma * gae_lam * non_done * last_gae
                advantages[t] = last_gae

            returns = advantages + buf_val
            ret_rms.update(returns)
            norm_returns = ((returns - ret_rms.mean) / ret_rms.std).astype(np.float32)

            # Flatten `(T, N)` -> `B_tot = T * N`
            b_tot = T * N
            flat_obs = [buf_obs[t][i] for t in range(T) for i in range(N)]
            flat_z_ahu = [buf_z_ahu[t][i] for t in range(T) for i in range(N)]
            flat_z_glob = np.concatenate([buf_z_glob[t] for t in range(T)], axis=0)  # (B_tot, 3)
            flat_old_logp = buf_logp.reshape(b_tot)
            flat_adv = advantages.reshape(b_tot)
            flat_norm_ret = norm_returns.reshape(b_tot)
            flat_val_pred_old = buf_val.reshape(b_tot)
            flat_ret_unnorm = returns.reshape(b_tot)

            # Explained variance before update
            var_y = float(np.var(flat_ret_unnorm))
            explained_var_pre = float(1.0 - np.var(flat_ret_unnorm - flat_val_pred_old) / max(var_y, 1e-8))

            # Per-worker trajectory advantage normalization so extreme-loss climates (Fairbanks)
            # never drown out mild/arbitrage climates (Atlanta/Phoenix/Singapore) in multi-env batches!
            norm_adv_2d = np.zeros_like(advantages, dtype=np.float32)
            for env_i in range(N):
                col = advantages[:, env_i]
                c_std = float(np.std(col))
                if c_std > 1e-6:
                    norm_adv_2d[:, env_i] = (col - float(np.mean(col))) / c_std
                else:
                    norm_adv_2d[:, env_i] = 0.0
            flat_adv = norm_adv_2d.reshape(b_tot)
            flat_adv = (flat_adv - float(np.mean(flat_adv))) / (float(np.std(flat_adv)) + 1e-8)

            # Annealed zero-anchor coefficient
            active_upd = max(0, upd - int(args.prewarm_updates))
            cur_anchor_coef = max(0.001, float(args.zero_anchor_coef) * (0.965 ** active_upd))

            mb_size = min(int(args.minibatch_size), b_tot)
            pg_losses: list[float] = []
            v_losses: list[float] = []
            approx_kls: list[float] = []
            clip_fracs: list[float] = []
            ent_vals: list[float] = []
            kl_early_stop = False

            eff_epochs = int(args.ppo_epochs) * (2 if is_prewarm else 1)
            for _epoch in range(eff_epochs):
                perm = rng.permutation(b_tot)
                for start in range(0, b_tot, mb_size):
                    mb_idx = perm[start : start + mb_size]
                    mb_obs = [flat_obs[j] for j in mb_idx]
                    g_mb, a_mb, pg_mb, pa_mb, m_mb = _pad_obs_batch(mb_obs, device)

                    # Critic update
                    v_pred_norm = model.forward_critic(g_mb, a_mb, pg_mb, pa_mb, m_mb)
                    target_norm_t = torch.from_numpy(flat_norm_ret[mb_idx]).to(device)
                    v_loss = 0.5 * ((v_pred_norm - target_norm_t) ** 2).mean()

                    critic_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic_parameters(), 0.5)
                    critic_opt.step()
                    v_losses.append(float(v_loss.item()))

                    # Actor update (STRICTLY LOCKED during Critic Pre-warming!)
                    if not is_prewarm:
                        k_max_mb = a_mb.shape[1]
                        z_ahu_pad = np.zeros((len(mb_idx), k_max_mb, PER_AHU_ACT_DIM), dtype=np.float32)
                        for row_i, j in enumerate(mb_idx):
                            za = flat_z_ahu[j]
                            z_ahu_pad[row_i, : za.shape[0]] = za
                        z_ahu_mb = torch.from_numpy(z_ahu_pad).to(device)
                        z_glob_mb = torch.from_numpy(flat_z_glob[mb_idx]).to(device)
                        old_logp_mb = torch.from_numpy(flat_old_logp[mb_idx]).to(device)
                        adv_mb = torch.from_numpy(flat_adv[mb_idx]).to(device)

                        new_logp, entropy, anchor_l2 = model.evaluate_actions(
                            g_mb, a_mb, m_mb, z_ahu_mb, z_glob_mb
                        )
                        logratio = torch.clamp(new_logp - old_logp_mb, -10.0, 10.0)
                        ratio = torch.exp(logratio)

                        with torch.no_grad():
                            approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                            clip_frac = float((torch.abs(ratio - 1.0) > args.clip_coef).float().mean().item())
                        approx_kls.append(approx_kl)
                        clip_fracs.append(clip_frac)
                        ent_vals.append(float(entropy.mean().item()))

                        if approx_kl > 1.5 * float(args.target_kl):
                            kl_early_stop = True
                            break

                        pg_loss1 = -adv_mb * ratio
                        pg_loss2 = -adv_mb * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        actor_loss = (
                            pg_loss
                            - float(args.ent_coef) * entropy.mean()
                            + cur_anchor_coef * anchor_l2.mean()
                        )
                        actor_opt.zero_grad(set_to_none=True)
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(model.actor_parameters(), 0.5)
                        actor_opt.step()
                        pg_losses.append(float(pg_loss.item()))

                if kl_early_stop:
                    break

            # Post-update explained variance check on rollout batch
            with torch.no_grad():
                post_preds: list[np.ndarray] = []
                for start in range(0, b_tot, mb_size):
                    sub_obs = flat_obs[start : start + mb_size]
                    gs, as_, pgs, pas, ms = _pad_obs_batch(sub_obs, device)
                    vp = model.forward_critic(gs, as_, pgs, pas, ms).cpu().numpy() * ret_rms.std + ret_rms.mean
                    post_preds.append(vp)
                flat_val_post = np.concatenate(post_preds, axis=0)
            explained_var_post = float(1.0 - np.var(flat_ret_unnorm - flat_val_post) / max(var_y, 1e-8))

            tot_ram, main_ram, work_rams = measure_tree_ram_mb(vec_env.worker_pids)
            peak_ram_mb = max(peak_ram_mb, tot_ram)

            mean_rollout_kps = float(-np.mean(buf_rew) / max(args.reward_scale, 1e-9))
            dt_upd = time.time() - t_upd0
            fps = int(round(b_tot / max(dt_upd, 1e-3)))

            phase_str = "PREWARM" if is_prewarm else "PPO-ACT"
            mean_kl = float(np.mean(approx_kls)) if approx_kls else 0.0
            mean_vloss = float(np.mean(v_losses)) if v_losses else 0.0
            mean_pgloss = float(np.mean(pg_losses)) if pg_losses else 0.0

            print(
                f"[Upd {upd:03d}/{args.total_updates:03d} | {phase_str}] "
                f"steps={total_env_steps:7,d} | rollout_loss={mean_rollout_kps:.6f} | "
                f"v_loss={mean_vloss:.4f} | ev={explained_var_pre:+.3f}->{explained_var_post:+.3f} | "
                f"pg={mean_pgloss:+.4f} | kl={mean_kl:.4f} | RAM={tot_ram:.0f}MB | {fps} st/s ({dt_upd:.1f}s)"
            )

            last_completed_update = upd

            # Continuous checkpoint every 2 updates
            if upd % 2 == 0 or upd == args.total_updates:
                _save_checkpoint(upd, latest_ckpt_path)

            log_row: dict[str, Any] = {
                "update": upd,
                "phase": phase_str,
                "total_env_steps": total_env_steps,
                "rollout_kaggle_per_step": round(mean_rollout_kps, 7),
                "finished_ep_mean_kps": round(float(np.mean(ep_kps_finished)), 7) if ep_kps_finished else None,
                "v_loss": round(mean_vloss, 6),
                "explained_var_pre": round(explained_var_pre, 4),
                "explained_var_post": round(explained_var_post, 4),
                "pg_loss": round(mean_pgloss, 6),
                "approx_kl": round(mean_kl, 6),
                "ram_total_mb": round(tot_ram, 1),
                "guarded_steps": guarded_total,
                "elapsed_s": round(dt_upd, 2),
            }

            # Periodic OOD 8-Scenario Validation (reuses existing workers -> ZERO RAM spike!)
            should_eval = (
                not is_prewarm
                and int(args.eval_every) > 0
                and (upd % int(args.eval_every) == 0 or upd == args.total_updates)
            )
            if should_eval and not stop_requested:
                t_ev0 = time.time()
                cand_weights = model.export_numpy_actor_weights()
                val_rows = vec_env.evaluate_scenarios(
                    pool.val_scenarios,
                    num_steps=args.eval_steps,
                    actor_weights_dict=cand_weights,
                    occ_norm=0.0,
                    compare_v4_core=False,
                )
                val_kps = float(np.mean([r["kaggle_per_step"] for r in val_rows]))
                val_guard = sum(int(r["guarded_steps"]) for r in val_rows)
                delta_vs_v4 = 100.0 * (val_kps - v4_core_kps) / max(v4_core_kps, 1e-9)

                tot_ram_ev, _, _ = measure_tree_ram_mb(vec_env.worker_pids)
                peak_ram_mb = max(peak_ram_mb, tot_ram_ev)

                improved = (val_guard == 0) and (val_kps < best_val_kps - 1e-9)
                marker = "NEW BEST! SAVED best_v5_weights.npz" if improved else "no new best"
                if improved:
                    best_val_kps = val_kps
                    np.savez_compressed(best_npz_path, **cand_weights)
                    _save_checkpoint(upd, best_ckpt_path)
                    _save_checkpoint(upd, latest_ckpt_path)

                print(
                    f"  >>> [VAL-8 OOD @ {args.eval_steps} steps] V5={val_kps:.6f} vs V4-Core={v4_core_kps:.6f} "
                    f"({delta_vs_v4:+.3f}%) | guarded={val_guard} | RAM={tot_ram_ev:.0f}MB | "
                    f"{time.time()-t_ev0:.1f}s -> {marker}"
                )
                for r in val_rows:
                    sid = r["scenario_id"]
                    v4_s = float(v4_ref["per_scenario"].get(sid, r["kaggle_per_step"]))
                    v5_s = float(r["kaggle_per_step"])
                    dp = 100.0 * (v5_s - v4_s) / max(v4_s, 1e-9)
                    print(f"      - {sid:28s}: V5={v5_s:.6f} | V4-Core={v4_s:.6f} ({dp:+.2f}%) | guard={r['guarded_steps']}")
                val_report_path = ckpt_dir / f"val8_eval_upd{upd:03d}.json"
                val_report_path.write_text(
                    json.dumps(
                        {
                            "update": upd,
                            "total_env_steps": total_env_steps,
                            "eval_steps": args.eval_steps,
                            "v5_mean_kps": val_kps,
                            "v4_core_mean_kps": v4_core_kps,
                            "delta_pct": delta_vs_v4,
                            "guarded_steps": val_guard,
                            "improved": improved,
                            "per_scenario": {
                                r["scenario_id"]: {
                                    "v5": r["kaggle_per_step"],
                                    "v4_core": v4_ref["per_scenario"].get(r["scenario_id"]),
                                    "guarded_steps": r["guarded_steps"],
                                }
                                for r in val_rows
                            },
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                log_row["val_kps"] = round(val_kps, 7)
                log_row["val_vs_v4_pct"] = round(delta_vs_v4, 4)
                log_row["val_guarded"] = val_guard

                # Re-seed active training episodes on workers after validation
                if upd < args.total_updates and not stop_requested:
                    cur_obs = vec_env.reset_all([pool.sample_rollout_spec(rng) for _ in range(args.num_envs)])

            with open(history_jsonl_path, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(log_row) + "\n")

    finally:
        if last_completed_update >= start_update:
            _save_checkpoint(last_completed_update, latest_ckpt_path)
            print(f"[CHECKPOINT] Saved clean latest checkpoint at update {last_completed_update} -> {latest_ckpt_path}")
        spawned_pids = list(vec_env.worker_pids)
        vec_env.close()
        surviving = [pid for pid in spawned_pids if psutil.pid_exists(pid)]
        print(
            f"[CLEANUP] All workers closed | Peak Total RAM = {peak_ram_mb:.1f} MB ({peak_ram_mb/1024.0:.2f} GB) | "
            f"Surviving child workers = {len(surviving)}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
