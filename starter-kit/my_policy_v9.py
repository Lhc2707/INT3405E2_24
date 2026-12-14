"""Context-Adaptive Building & TOU Physics Policy (`my_policy_v9.py`).

Pure NumPy / stdlib implementation (`numpy`, `math`, `re`, `base64`, `io`, `zlib`,
`collections`) inheriting cleanly from `BreakthroughV85Policy` (`V8.5-Core`:
2-pass cooperative multi-AHU shared pump + large-building selective Per-AHU JIT
anchored on `V8-Local` `0.00931` Kaggle LB) without modifying any V1-V8.5 files.

Architecture (`d = 18` drift-proof structured contextual parameters trained via
Full-Covariance Mirrored CMA-ES, locking online filter rates `UA_NIGHT_RATE` &
`OCC_MAX_SPREAD` to `V8-Local` `0.00931`):
  - At every macro-interval (hourly = 12 steps, plus step 0 and morning comfort
    onset, eliminating 5-minute chattering), computes 6 zero-centered dimensionless
    Kaggle-legal context signals `c(t) in [-1.5, +1.5]^6`:
      0. `c_cold`         : Cold / subarctic ambient severity
      1. `c_hot_diurnal`  : Hot high-swing desert/temperate economizer potential
      2. `c_tropical`     : Warm-night flat 24/7 humid cooling regime (e.g. Singapore)
      3. `c_leaky`        : Envelope leakiness (`L_ext / area` + learned `ua_z / area`)
      4. `c_scale`        : Multi-zone / multi-AHU building scale (`log(nz/45)`, `log(na/4.5)`)
      5. `c_tou_peak`     : Intraday TOU electricity/carbon phase (`+1` peak 12-18h, `-0.8` pre-peak)
  - Computes smooth bounded latent residual:
      `z_eff(t) = z_anchor_V85 + MAX_DELTA_Z * tanh((W_ctx @ c(t) + b_ctx) / MAX_DELTA_Z)`
    and updates `BreakthroughV85Policy` via `apply_latent_vector(z_eff(t))`.
    - Exact Zero-Regression Property: at `theta = np.zeros(18)`, `z_eff(t) == z_anchor_V85`
      identically at every step (`0.0000%` bit-exact `V8.5-Local` parity, `guarded = 0`).
"""

from __future__ import annotations

import base64
from collections import deque
import io
import math
from pathlib import Path
from typing import Any
import zlib

import numpy as np

if "BreakthroughV85Policy" not in globals():
    from my_policy_v8 import (
        V8_PARAM_DIM,
        V8_PARAM_NAMES,
        decode_v8_params_b64,
        load_v8_params_npz,
    )
    from my_policy_v8_5 import BreakthroughV85Policy


# Default V8-Local anchor Base64 (`0.00931` Kaggle LB, `best_v8_params.npz` in V8.5-Core)
V9_DEFAULT_ANCHOR_B64: str = (
    "eNoL8GZm0WWAAEWGsMsSZv+hgJVBhKFKL6+gkpFBgEGBEaIERk/2C/UNiGRkKGOoVk9JLU4uUrdS"
    "ULdJs1DXUVBPyy8qKUrMi88vSkkFibsl5hSnAsWLMxILUoF8DSMDHU0dhVoF8gEXr195lS/fA/us"
    "T1dyDrx+b/+I9alAle2v/RI3/hW9lT5kf0bYVyVG/dZ+hw8fktL3B+7v4+ldP/HkdXubxUHbNwb+"
    "tI9RWX5IsmbNfg2j94HPt9yzf3GkpbhEaP/+3yJRztKZF/ffcPzwpdv3nL3KrTtbX05+sf/7iama"
    "PkLP7Gd0ZS9jlnm032d3tLNm2ZX9OjavZ93x3LafLZOnnd3w2f5mr61Xj3Dc3R/gzciky4AasKCw"
    "A2FWBgRoAIcnOJgDvFnZQBxGIDQG0uFgKQCs/4Ni"
)

# Embedded Base64+zlib `.npz` payload for standalone Kaggle submission (`z_anchor` + `theta in R^18`).
# Empty string => exact Zero-Init `theta = np.zeros(18)` == 100.000% V8.5-Local parity!
V9_EMBEDDED_WEIGHTS_B64: str = ""

V9_CONTEXT_NAMES: tuple[str, ...] = (
    "BIAS",           # 0: Constant 1.0 (re-centers V8-Local 0.00931 anchor for V8.5 cooperative pump/JIT physics)
    "C_COLD",         # 1: Cold / subarctic heating severity
    "C_HOT_DIURNAL",  # 2: Hot diurnal swing / morning economizer potential
    "C_TROPICAL",     # 3: Warm-night flat 24/7 humid cooling regime
    "C_LEAKY",        # 4: Envelope leakiness (facade perimeter ratio + online learned ua_z)
    "C_SCALE",        # 5: Building zone & AHU scale
    "C_TOU_PEAK",     # 6: Intraday TOU peak (+1.0 at 12-18h 20c) vs pre-peak (-0.8 at 07-12h)
)

# Exact 18-dimensional drift-proof `(param_name, target_v8_knob, ctx_feature, gain_scale, description)`
# Note: Online filter learning rates (`MASS_RATE`, `DISTURBANCE_RATE`, `UA_NIGHT_RATE`) and
# departure noise gate (`OCC_MAX_SPREAD`) are intentionally locked to V8-Local (`0.00931` Kaggle LB)
# to guarantee zero 30-day parameter drift and allow fast 4-day (`1152`-step) CMA-ES rollouts.
V9_PARAM_SPECS: tuple[tuple[str, str, str, float, str], ...] = (
    # Group A: Global V8.5-Local Residual Bias Re-Centering (4 params)
    ("bias_DESIGN_PUMP_BAR", "DESIGN_PUMP_BAR", "BIAS", 0.40, "Global shared pump reference head re-centering"),
    ("bias_JIT_LEAD_SCALE", "JIT_LEAD_SCALE", "BIAS", 0.35, "Global morning JIT lead-scale re-centering"),
    ("bias_BASE_MARGIN_HEAT", "BASE_MARGIN_HEAT", "BIAS", 0.35, "Global heating margin fine re-centering"),
    ("bias_BASE_MARGIN_COOL", "BASE_MARGIN_COOL", "BIAS", 0.35, "Global cooling margin fine re-centering"),
    # Group B: Multi-Climate Regime Adaptation across all 5 climates (7 params)
    ("cold_BASE_MARGIN_HEAT", "BASE_MARGIN_HEAT", "C_COLD", 0.55, "Cold-severity -> heating comfort safety margin"),
    ("cold_OCC_W_COLD", "OCC_W_SCALE_COLD", "C_COLD", 0.55, "Cold-severity -> occupied heating comfort weight"),
    ("cold_HOT_WATER_MIN", "HOT_WATER_MIN", "C_COLD", 0.65, "Cold-severity -> minimum boiler supply temp floor"),
    ("cold_ZERO_OA_MICRO_K", "ZERO_OA_MICRO_K", "C_COLD", 0.55, "Cold-severity -> zero-OA-tax floor co-heating buffer"),
    ("diurnal_PRECOOL_BONUS", "PRECOOL_BONUS_SCALE", "C_HOT_DIURNAL", 0.65, "Hot diurnal swing -> morning free-economizer credit"),
    ("tropical_PRECOOL_BONUS", "PRECOOL_BONUS_SCALE", "C_TROPICAL", 0.65, "24/7 warm-night tropical -> suppress wasted fan pre-cool"),
    ("tropical_BASE_MARGIN_COOL", "BASE_MARGIN_COOL", "C_TROPICAL", 0.55, "24/7 tropical regime -> cooling margin decoupling"),
    # Group C: Envelope Leakiness & Multi-AHU Building Scale Adaptation (4 params)
    ("leaky_JIT_LEAD_SCALE", "JIT_LEAD_SCALE", "C_LEAKY", 0.60, "Envelope leakiness -> morning pre-heat lead multiplier"),
    ("leaky_PRECOND_OFFSET", "PRECOND_STEPS_OFFSET", "C_LEAKY", 0.55, "Envelope leakiness -> pre-conditioning ramp steepness"),
    ("scale_DESIGN_PUMP_BAR", "DESIGN_PUMP_BAR", "C_SCALE", 0.55, "Building AHU scale -> shared pump reference bar"),
    ("scale_OFF_NEGLECT_K", "OFF_NEGLECT_REAL_VIOL_K", "C_SCALE", 0.50, "Building zone scale -> AHU-OFF neglect guard"),
    # Group D: Intraday TOU Electricity & Carbon Arbitrage (3 params)
    ("tou_BASE_MARGIN_COOL", "BASE_MARGIN_COOL", "C_TOU_PEAK", 0.55, "TOU peak vs pre-peak -> pre-cool & peak-coast margin"),
    ("tou_OCC_W_HOT", "OCC_W_SCALE_HOT", "C_TOU_PEAK", 0.50, "TOU peak vs pre-peak -> chiller/fan comfort trade-off"),
    ("tou_OFF_NEGLECT_K", "OFF_NEGLECT_REAL_VIOL_K", "C_TOU_PEAK", 0.45, "TOU peak vs pre-peak -> peak-hour AHU-OFF tolerance"),
)

V9_PARAM_DIM: int = len(V9_PARAM_SPECS)
V9_PARAM_NAMES: tuple[str, ...] = tuple(s[0] for s in V9_PARAM_SPECS)
_V8_KNOB_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(V8_PARAM_NAMES)}
_V9_CTX_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(V9_CONTEXT_NAMES)}

# Precompute sparse routing indices for O(1) `< 0.005 ms` projection
_ROUTE_KNOB_IDX = np.array([_V8_KNOB_TO_IDX[s[1]] for s in V9_PARAM_SPECS], dtype=np.int32)
_ROUTE_CTX_IDX = np.array([_V9_CTX_TO_IDX[s[2]] for s in V9_PARAM_SPECS], dtype=np.int32)
_ROUTE_GAINS = np.array([float(s[3]) for s in V9_PARAM_SPECS], dtype=np.float64)


def encode_v9_weights_b64(
    theta: np.ndarray,
    z_anchor: np.ndarray,
    extra_meta: dict[str, Any] | None = None,
) -> str:
    """Compress V9 contextual vector `theta in R^24` + `z_anchor in R^20` into Base64."""
    th = np.asarray(theta, dtype=np.float64).reshape(V9_PARAM_DIM)
    za = np.asarray(z_anchor, dtype=np.float64).reshape(V8_PARAM_DIM)
    buf = io.BytesIO()
    payload: dict[str, Any] = {"theta": th, "z_anchor": za}
    if extra_meta:
        for k, v in extra_meta.items():
            if isinstance(v, (int, float)):
                payload[f"meta_{k}"] = np.array([v], dtype=np.float64)
    np.savez(buf, **payload)
    return base64.b64encode(zlib.compress(buf.getvalue(), level=9)).decode("ascii")


def decode_v9_weights_b64(b64_str: str) -> tuple[np.ndarray, np.ndarray]:
    """Decode Base64+zlib V9 weights into `(theta [24], z_anchor [20])`."""
    clean = "".join(b64_str.strip().split())
    if not clean:
        return np.zeros(V9_PARAM_DIM, dtype=np.float64), decode_v8_params_b64(V9_DEFAULT_ANCHOR_B64)
    raw = zlib.decompress(base64.b64decode(clean.encode("ascii")))
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        theta = np.asarray(data["theta"], dtype=np.float64).reshape(V9_PARAM_DIM)
        if "z_anchor" in data:
            z_anchor = np.asarray(data["z_anchor"], dtype=np.float64).reshape(V8_PARAM_DIM)
        else:
            z_anchor = decode_v8_params_b64(V9_DEFAULT_ANCHOR_B64)
    return theta, z_anchor


def save_v9_weights_npz(
    path: Path | str,
    theta: np.ndarray,
    z_anchor: np.ndarray,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    th = np.asarray(theta, dtype=np.float64).reshape(V9_PARAM_DIM)
    za = np.asarray(z_anchor, dtype=np.float64).reshape(V8_PARAM_DIM)
    arrays: dict[str, Any] = {
        "theta": th,
        "z_anchor": za,
        "param_names": np.array(V9_PARAM_NAMES),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if isinstance(v, (int, float)):
                arrays[f"meta_{k}"] = np.array([v], dtype=np.float64)
    np.savez(out, **arrays)
    return out


def load_v9_weights_npz(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as data:
        theta = np.asarray(data["theta"], dtype=np.float64).reshape(V9_PARAM_DIM)
        if "z_anchor" in data:
            z_anchor = np.asarray(data["z_anchor"], dtype=np.float64).reshape(V8_PARAM_DIM)
        else:
            z_anchor = decode_v8_params_b64(V9_DEFAULT_ANCHOR_B64)
    return theta, z_anchor


class BreakthroughV9Policy(BreakthroughV85Policy):
    """V9 Context-Adaptive Physics Policy built on top of V8.5-Core."""

    name = "breakthrough_physics_v9"

    MACRO_UPDATE_STEPS: int = 12  # Update contextual parameters hourly (zero 5-min chattering)
    MAX_CONTEXT_DELTA_Z: float = 0.85

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any = None,
        *,
        theta: np.ndarray | list[float] | None = None,
        z_anchor: np.ndarray | list[float] | None = None,
        v9_weights_npz_path: Path | str | None = None,
        v9_weights_b64: str | None = None,
        anchor_v8_npz_path: Path | str | None = None,
    ) -> None:
        # Resolve `(theta, z_anchor)` priority cleanly
        resolved_anchor: np.ndarray | None = None
        if anchor_v8_npz_path is not None and Path(anchor_v8_npz_path).exists():
            resolved_anchor = load_v8_params_npz(anchor_v8_npz_path)

        if theta is not None:
            th_init = np.asarray(theta, dtype=np.float64).reshape(V9_PARAM_DIM)
            if z_anchor is not None:
                za_init = np.asarray(z_anchor, dtype=np.float64).reshape(V8_PARAM_DIM)
            elif resolved_anchor is not None:
                za_init = resolved_anchor
            else:
                za_init = decode_v8_params_b64(V9_DEFAULT_ANCHOR_B64)
        elif v9_weights_npz_path is not None and Path(v9_weights_npz_path).exists():
            th_init, za_init = load_v9_weights_npz(v9_weights_npz_path)
        elif v9_weights_b64 is not None and v9_weights_b64.strip():
            th_init, za_init = decode_v9_weights_b64(v9_weights_b64)
        elif V9_EMBEDDED_WEIGHTS_B64.strip():
            th_init, za_init = decode_v9_weights_b64(V9_EMBEDDED_WEIGHTS_B64)
        else:
            th_init = np.zeros(V9_PARAM_DIM, dtype=np.float64)
            if z_anchor is not None:
                za_init = np.asarray(z_anchor, dtype=np.float64).reshape(V8_PARAM_DIM)
            elif resolved_anchor is not None:
                za_init = resolved_anchor
            else:
                za_init = decode_v8_params_b64(V9_DEFAULT_ANCHOR_B64)

        self._v9_z_anchor = za_init.copy()
        self._v9_theta = np.zeros(V9_PARAM_DIM, dtype=np.float64)
        self._v9_is_zero = True
        self._v9_tout_24h: deque[float] = deque(maxlen=288)
        self._v9_prev_now: bool = False
        self._v9_perim_ratio: float = 0.16
        self._v9_scale_feat: float = 0.0
        self._v9_last_ctx = np.zeros(len(V9_CONTEXT_NAMES), dtype=np.float64)

        super().__init__(
            building_meta_data,
            action_spec,
            latent_z=self._v9_z_anchor,
            enable_lag_aligned_graph=False,
            enable_verified_1p_release=False,
            enable_selective_pahu_jit=True,
            pahu_min_ahus=8,
            enable_two_pass_shared_pump=True,
            enable_convex_preheat=False,
            enable_convex_preheat_glide=False,
        )

        # Static geometry context computed once from `zone_map` & building dimensions
        tot_area = float(np.sum(self.area)) if hasattr(self, "area") and self.area.size > 0 else 120.0 * max(1, self.nz)
        tot_lext = float(np.sum(self.l_ext)) if hasattr(self, "l_ext") and self.l_ext.size > 0 else 0.16 * tot_area
        self._v9_perim_ratio = tot_lext / max(tot_area, 1.0)
        self._v9_scale_feat = float(
            np.clip(
                0.5 * math.log(max(1, self.nz) / 45.0) + 0.5 * math.log(max(1, self.na) / 4.5),
                -1.2,
                1.2,
            )
        )

        self.apply_v9_theta(th_init)
        self.reset()

    def apply_v9_theta(self, theta: np.ndarray | list[float] | None) -> None:
        if theta is None:
            vec = np.zeros(V9_PARAM_DIM, dtype=np.float64)
        else:
            vec = np.asarray(theta, dtype=np.float64).reshape(V9_PARAM_DIM).copy()
        self._v9_theta = vec
        self._v9_is_zero = bool(np.all(np.abs(vec) <= 1e-12))
        if self._v9_is_zero:
            self.apply_latent_vector(self._v9_z_anchor)

    def reset(self) -> None:
        self._v9_tout_24h = deque(maxlen=288)
        self._v9_prev_now = False
        self._v9_last_ctx = np.zeros(len(V9_CONTEXT_NAMES), dtype=np.float64)
        if hasattr(self, "_v9_z_anchor"):
            self.apply_latent_vector(self._v9_z_anchor)
        super().reset()
        if hasattr(self, "stats"):
            self.stats["v9_ctx_updates"] = 0

    def _compute_v9_context(self, obs: np.ndarray) -> tuple[np.ndarray, bool]:
        outside_vals = [
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ]
        t_out = float(np.mean(outside_vals)) if outside_vals else 290.0
        self._v9_tout_24h.append(t_out)

        t_amb = float(self.ambient_ewma) if self.ambient_ewma is not None else t_out
        t_min_24 = float(min(self._v9_tout_24h))
        t_max_24 = float(max(self._v9_tout_24h))
        diurnal_span = max(0.0, t_max_24 - t_min_24)

        hour, day = self._clock(obs)
        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        is_wknd = (day is not None and day >= 5) or self.day_off

        # 1. Cold severity
        c_cold = float(np.clip((283.0 - t_amb) / 18.0, -1.0, 1.5))
        # 2. Hot high-diurnal swing (Phoenix / temperate summer vs flat tropical)
        c_hot_diurnal = float(
            np.clip(max(0.0, (t_max_24 - 295.0) / 9.0) * ((diurnal_span - 3.5) / 8.5), -0.4, 1.5)
        )
        # 3. Warm-night flat 24/7 humid tropical regime (Singapore: T_min > 294 K)
        c_tropical = float(np.clip((t_min_24 - 294.5) / 5.5, -0.8, 1.3))
        # 4. Envelope leakiness (static facade perimeter ratio + online learned nighttime UA)
        ua_m2 = float(np.mean(self.ua / np.maximum(self.area, 1.0))) if hasattr(self, "ua") else 0.0
        perim_term = (self._v9_perim_ratio - 0.16) / 0.08 if self._v9_perim_ratio > 1e-4 else 0.0
        ua_term = (ua_m2 - 0.08) / 0.18 if ua_m2 > 1e-4 else 0.0
        c_leaky = float(np.clip(0.55 * perim_term + 0.65 * ua_term, -1.2, 1.5))
        # 5. Building scale
        c_scale = self._v9_scale_feat
        # 6. Intraday TOU phase (weekday 12:00-18:00 peak 20c vs 06:30-11:55 pre-peak 18c)
        if not is_wknd and now_flag:
            if 12.0 <= hour < 18.25:
                c_tou = 1.0
            elif 6.5 <= hour < 12.0:
                c_tou = -0.8
            else:
                c_tou = 0.0
        else:
            c_tou = 0.0

        ctx = np.array(
            [1.0, c_cold, c_hot_diurnal, c_tropical, c_leaky, c_scale, c_tou],
            dtype=np.float64,
        )
        return ctx, now_flag

    def _maybe_update_contextual_params(self, obs: np.ndarray) -> None:
        if self._v9_is_zero:
            return

        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        ctx, now_flag = self._compute_v9_context(obs_arr)
        onset_change = now_flag != self._v9_prev_now
        self._v9_prev_now = now_flag

        if self.k > 0 and (self.k % self.MACRO_UPDATE_STEPS != 0) and (not onset_change):
            return

        self._v9_last_ctx = ctx
        raw_delta = np.zeros(V8_PARAM_DIM, dtype=np.float64)
        contrib = self._v9_theta * _ROUTE_GAINS * ctx[_ROUTE_CTX_IDX]
        np.add.at(raw_delta, _ROUTE_KNOB_IDX, contrib)

        cap = self.MAX_CONTEXT_DELTA_Z
        smooth_delta = cap * np.tanh(raw_delta / cap)
        z_eff = self._v9_z_anchor + smooth_delta
        self.apply_latent_vector(z_eff)
        self.stats["v9_ctx_updates"] = self.stats.get("v9_ctx_updates", 0) + 1

    def _decide(self, obs):
        if not self._v9_is_zero:
            self._maybe_update_contextual_params(obs)
        return super()._decide(obs)
