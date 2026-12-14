#!/usr/bin/env python3
"""Supervisory-level RL environment wrapping the real Smart Buildings simulator.

Each macro-step (`step(sup_action)`) applies a 4D supervisory action in [-1, 1]^4
to the underlying physics controller (`SupervisoryHybridPolicy`), advances the
real `HybridActionEnvironment` by 6 simulator steps (30 minutes), and returns:
  - 12 zone-invariant building-level features,
  - the exact sum of the 6 real simulator rewards,
  - terminated, truncated, info.

Supports short-episode slicing (e.g., 3-5 days = 864-1440 simulator steps) on
real simulator scenarios for fast multi-climate training without synthetic data.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from smart_buildings.my_policy import (  # noqa: E402
    SUP_IN_DIM,
    SUP_INTERVAL,
    SUP_OUT_DIM,
    SupervisoryHybridPolicy,
)
from smart_buildings.evaluate import (  # noqa: E402
    DEFAULT_SCENARIOS_DIR,
    create_building_meta_data,
    load_hybrid_environment,
    validate_action,
)
from smart_buildings.smart_control.simulator.stochastic_convection_simulator import (  # noqa: E402
    _seed_kernel_rng,
)


def _parse_gin_int(gin_path: Path, pattern: str, default: int) -> int:
    try:
        text = gin_path.read_text(encoding="utf-8", errors="ignore")
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    except OSError:
        pass
    return default


class SupervisoryEnv(gym.Env):
    """Macro-step (30-minute / 6 simulator steps) wrapper over real Smart Buildings env."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        building: str = "building_train_1",
        weather: str = "atlanta_2",
        scenarios_dir: Path | str = DEFAULT_SCENARIOS_DIR,
        config_dir: Path | str | None = None,
        max_sim_steps: int = 8640,
        start_offset_steps: int = 0,
        macro_interval: int = SUP_INTERVAL,
    ) -> None:
        super().__init__()
        base_dir = Path(scenarios_dir)
        if not base_dir.is_absolute():
            base_dir = PROJECT_ROOT / base_dir

        if config_dir is not None:
            resolved_dir = Path(config_dir)
            if not resolved_dir.is_absolute():
                resolved_dir = PROJECT_ROOT / resolved_dir
        else:
            resolved_dir = base_dir / building / weather

        gin_config_path = resolved_dir / "config.gin"
        if not gin_config_path.exists():
            raise FileNotFoundError(
                f"Real scenario config.gin not found at {gin_config_path}. "
                "Synthetic fallback is strictly disabled."
            )

        self.building_name = resolved_dir.parent.name
        self.weather_name = resolved_dir.name
        self.scenario_key = f"{self.building_name}/{self.weather_name}"
        self.config_dir = resolved_dir
        self.gin_config_path = gin_config_path

        self._convection_seed = _parse_gin_int(
            gin_config_path, r"StochasticConvectionSimulator\.seed\s*=\s*(\d+)", 5
        )
        self._occupancy_seed = _parse_gin_int(
            gin_config_path, r"RandomizedArrivalDepartureOccupancy\.seed\s*=\s*(\d+)", 17321
        )

        # Load the real HybridActionEnvironment identically to evaluate.py
        self.env = load_hybrid_environment(gin_config_path)
        self.env.metrics_path = None
        self.env._occupancy_normalization_constant = 125.0

        self.building_meta_data = create_building_meta_data(self.env, resolved_dir)
        self.action_spec = self.env.action_spec()
        self.policy = SupervisoryHybridPolicy(self.building_meta_data, self.action_spec)

        self._base_start_timestamp: pd.Timestamp = (
            self.env.building.simulator._start_timestamp
        )
        self.macro_interval = int(macro_interval)
        self.max_sim_steps = int(max_sim_steps)
        self.start_offset_steps = int(start_offset_steps)

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(SUP_IN_DIM,), dtype=np.float64
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(SUP_OUT_DIM,), dtype=np.float32
        )

        self._last_raw_obs: np.ndarray | None = None
        self._sim_steps_run: int = 0
        self._macro_steps_run: int = 0
        self._episode_reward: float = 0.0

    def _reseed_real_simulator(self, seed_offset: int = 0) -> None:
        """Deterministically reset convection and occupancy RNGs for repeatable real rollouts."""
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

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        offset_steps = int(opts.get("start_offset_steps", self.start_offset_steps))
        if "max_sim_steps" in opts:
            self.max_sim_steps = int(opts["max_sim_steps"])
        seed_offset = int(opts.get("seed_offset", 0))

        step_sec = float(self.env.building.simulator.time_step_sec)
        self.env.building.simulator._start_timestamp = (
            self._base_start_timestamp
            + pd.Timedelta(seconds=offset_steps * step_sec)
        )

        self._reseed_real_simulator(seed_offset=seed_offset)
        raw_obs, _ = self.env.reset()
        self.policy.reset()

        self._last_raw_obs = raw_obs
        self._sim_steps_run = 0
        self._macro_steps_run = 0
        self._episode_reward = 0.0

        sup_obs = self.policy.prepare_macro_observation(raw_obs)
        info = {
            "scenario": self.scenario_key,
            "sim_steps": 0,
            "timestamp": str(self.env.building.current_timestamp),
        }
        return sup_obs.copy(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._last_raw_obs is None:
            raise RuntimeError("SupervisoryEnv.reset() must be called before step().")

        sup_action = np.clip(
            np.asarray(action, dtype=np.float64).reshape(SUP_OUT_DIM), -1.0, 1.0
        )
        self.policy.set_external_supervisor_output(sup_action)

        macro_reward = 0.0
        micro_steps = 0
        terminated = False
        truncated = False

        remaining = self.max_sim_steps - self._sim_steps_run
        steps_to_run = min(self.macro_interval, max(0, remaining))

        for _ in range(steps_to_run):
            hybrid_act = self.policy.get_action(self._last_raw_obs)
            valid_act = validate_action(hybrid_act, self.action_spec)
            raw_obs, reward, env_term, env_trunc, _ = self.env.step(valid_act)
            r_val = float(reward)
            macro_reward += r_val
            self._episode_reward += r_val
            self._last_raw_obs = raw_obs
            self._sim_steps_run += 1
            micro_steps += 1

            if env_term or env_trunc:
                terminated = bool(env_term)
                truncated = bool(env_trunc)
                break
            if self._sim_steps_run >= self.max_sim_steps:
                if self._sim_steps_run >= 8640:
                    terminated = True
                else:
                    truncated = True
                break

        self._macro_steps_run += 1

        if not (terminated or truncated):
            next_sup_obs = self.policy.prepare_macro_observation(self._last_raw_obs)
        else:
            next_sup_obs = self.policy._last_sup_features.copy()

        cool_shift, heat_shift, elec_scale, margin_scale = (
            self.policy.map_supervisor_output(sup_action)
        )
        info = {
            "scenario": self.scenario_key,
            "micro_steps": micro_steps,
            "sim_steps": self._sim_steps_run,
            "macro_steps": self._macro_steps_run,
            "episode_reward": self._episode_reward,
            "cool_shift": cool_shift,
            "heat_shift": heat_shift,
            "elec_scale": elec_scale,
            "margin_scale": margin_scale,
        }
        return next_sup_obs.copy(), float(macro_reward), terminated, truncated, info


def rollout_supervisor_weights(
    env: SupervisoryEnv,
    flat_weights: np.ndarray,
    max_sim_steps: int | None = None,
    start_offset_steps: int = 0,
) -> dict[str, Any]:
    """Evaluate a flat parameter vector (276 params) on a SupervisoryEnv slice."""
    opts: dict[str, Any] = {"start_offset_steps": start_offset_steps}
    if max_sim_steps is not None:
        opts["max_sim_steps"] = int(max_sim_steps)

    obs, _ = env.reset(options=opts)
    env.policy.set_flat_weights(flat_weights)

    total_reward = 0.0
    macro_steps = 0
    while True:
        sup_action = env.policy.forward_supervisor(obs)
        obs, reward, terminated, truncated, info = env.step(sup_action)
        total_reward += reward
        macro_steps += 1
        if terminated or truncated:
            break

    return {
        "scenario": env.scenario_key,
        "total_reward": float(total_reward),
        "sim_steps": int(info["sim_steps"]),
        "macro_steps": int(macro_steps),
    }

