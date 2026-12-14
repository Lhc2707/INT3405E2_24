"""CMA-ES Tunable Geometry-Aware Physics Policy (`my_policy_v8.py`).

Pure NumPy / stdlib implementation (`numpy`, `math`, `re`, `base64`, `io`, `zlib`)
inheriting cleanly from `BreakthroughV7Policy` in `V7-GraphExact` configuration
(`enable_graph_obs=True`, `enable_bayes_occ=True`, `occ_strict_precision=True`,
`enable_per_ahu_jit=False`, `enable_empty_ahu_gate=False`) without modifying any
V1-V7 files.

Exposes an exact 20-dimensional latent parameter vector `z in R^20` mapped
smoothly via asymmetric `tanh(z)` into bounded physical domain intervals:
  - At `z = 0` (`np.zeros(20)`), every parameter equals its exact `V7-GraphExact`
    default and `BreakthroughV8Policy` reproduces `V7-GraphExact` bit-for-bit
    (`0.0000%` zero-regression parity, `guarded_steps = 0`).
  - Splits `BASE_MARGIN` into decoupled `BASE_MARGIN_HEAT` and `BASE_MARGIN_COOL`.
  - Adds true multi-day Pre-conditioning trajectory parameters (`JIT_LEAD_SCALE`,
    `PRECOND_STEPS_OFFSET`, `PRECOND_W_SCALE`) in Group 4.
  - Uses tight 30-day drift-safe bounds on online observer learning rates
    (`MASS_RATE`, `DISTURBANCE_RATE`, `UA_NIGHT_RATE`) in Group 1.
"""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
import zlib

if "BreakthroughV7Policy" not in globals():
    from my_policy_v7 import BreakthroughV7Policy


# Embedded Base64+zlib `.npz` payload for standalone Kaggle submission inference.
# Empty string => exact Zero-Init (`z = np.zeros(20)` == 100.000% V7-GraphExact).
V8_EMBEDDED_PARAMS_B64: str = ""


# Exact 20-dimensional parameter specification:
# (name, group, default_p0, min_val, max_val, description)
V8_PARAM_SPECS: tuple[tuple[str, str, float, float, float, str], ...] = (
    # Group 1: Online RC, Envelope & Graph Deconvolution Observer (5 params, narrow 30-day drift-safe bounds)
    ("MASS_RATE", "G1_observer", 0.022, 0.015, 0.032, "Thermal mass EWMA tracking rate (tight 30d-safe)"),
    ("DISTURBANCE_RATE", "G1_observer", 0.50, 0.38, 0.62, "Internal heat disturbance adaptation rate (tight 30d-safe)"),
    ("UA_NIGHT_RATE", "G1_observer", 0.015, 0.008, 0.025, "Nighttime facade conductance learning rate (tight 30d-safe)"),
    ("G_INT_W_PER_MK", "G1_observer", 7.50, 4.50, 11.00, "Inter-zone gypsum partition conductance prior W/(m*K)"),
    ("G_EXT_W_PER_MK", "G1_observer", 4.35, 2.20, 7.00, "Exterior facade flux-step conductance prior W/(m*K)"),
    # Group 2: Decoupled Comfort Margins & Climate-Adaptive Valuation (6 params)
    ("BASE_MARGIN_HEAT", "G2_comfort", 0.015, 0.004, 0.055, "Decoupled heating comfort lower-band safety margin (K)"),
    ("BASE_MARGIN_COOL", "G2_comfort", 0.015, 0.004, 0.055, "Decoupled cooling comfort upper-band safety margin (K)"),
    ("MARGIN_SIGMA", "G2_comfort", 0.75, 0.35, 1.35, "Adaptive zone noise-to-margin multiplier"),
    ("OCC_W_SCALE_COLD", "G2_comfort", 1.00, 0.78, 1.32, "Occupied comfort weight multiplier in cold/heating regime"),
    ("OCC_W_SCALE_HOT", "G2_comfort", 1.00, 0.78, 1.32, "Occupied comfort weight multiplier in hot/cooling regime"),
    ("OFF_NEGLECT_REAL_VIOL_K", "G2_comfort", 0.22, 0.12, 0.36, "AHU-OFF gating vs occupied violation guard threshold (K)"),
    # Group 3: Graph-Exact Occupancy Departure & Free-Economizer Pre-Cooling (4 params)
    ("OCC_MAX_SPREAD", "G3_occ_econ", 0.30, 0.22, 0.40, "MAD noise spread gate for 100%-precision departure crediting"),
    ("OCC_ONE_LOW", "G3_occ_econ", 0.62, 0.50, 0.74, "Lower normalized 70W signature threshold for 1-person credit"),
    ("ZERO_OA_MICRO_K", "G3_occ_econ", 0.18, 0.04, 0.36, "Zero-OA-tax cold-weather floor co-heating micro-buffer (K)"),
    ("PRECOOL_BONUS_SCALE", "G3_occ_econ", 1.00, 0.40, 1.85, "Morning zero-chiller free-economizer pre-cooling credit scale"),
    # Group 4: Pre-Conditioning (JIT), Shared Pump & Boiler Plant (5 params)
    ("JIT_LEAD_SCALE", "G4_precond_plant", 1.00, 0.78, 1.28, "Multi-day JIT pre-conditioning lead-hours multiplier"),
    ("PRECOND_STEPS_OFFSET", "G4_precond_plant", 2.50, 1.00, 4.50, "Pre-conditioning ramp horizon step offset (wait*12 - offset)"),
    ("PRECOND_W_SCALE", "G4_precond_plant", 1.00, 0.70, 1.35, "Pre-conditioning comfort weight multiplier"),
    ("DESIGN_PUMP_BAR", "G4_precond_plant", 4.50, 3.20, 6.50, "Reference shared hot-water pump differential pressure (bar)"),
    ("HOT_WATER_MIN", "G4_precond_plant", 314.0, 311.0, 318.0, "Minimum active heating hot-water supply setpoint floor (K)"),
)

V8_PARAM_DIM: int = len(V8_PARAM_SPECS)
V8_PARAM_NAMES: tuple[str, ...] = tuple(spec[0] for spec in V8_PARAM_SPECS)


def decode_v8_latent_vector(z: np.ndarray | list[float] | None = None) -> dict[str, float]:
    """Smoothly map unconstrained `z in R^20` via asymmetric `tanh(z)` to physical values.

    Guarantees exact IEEE-754 identity `val == p0` whenever `|z_i| <= 1e-12`,
    and strictly monotonic smooth saturation `z -> (-inf, +inf) => (p_min, p_max)`
    with zero hard-clipping discontinuities.
    """
    if z is None:
        vec = np.zeros(V8_PARAM_DIM, dtype=np.float64)
    else:
        vec = np.asarray(z, dtype=np.float64).reshape(-1)
        if vec.size != V8_PARAM_DIM:
            raise ValueError(f"Expected V8 latent vector of length {V8_PARAM_DIM}, got {vec.size}")

    decoded: dict[str, float] = {}
    for idx, (name, _grp, p0, p_min, p_max, _desc) in enumerate(V8_PARAM_SPECS):
        zi = float(vec[idx])
        if not math.isfinite(zi) or abs(zi) <= 1e-12:
            decoded[name] = float(p0)
        else:
            u = math.tanh(zi)
            if u >= 0.0:
                decoded[name] = float(p0 + u * (p_max - p0))
            else:
                decoded[name] = float(p0 + u * (p0 - p_min))
    return decoded


def encode_v8_params_b64(z: np.ndarray, extra_meta: dict[str, Any] | None = None) -> str:
    """Compress latent vector `z` + decoded physical dict into an embedded Base64 `.npz` string."""
    vec = np.asarray(z, dtype=np.float64).reshape(V8_PARAM_DIM)
    buf = io.BytesIO()
    payload: dict[str, Any] = {"z": vec}
    if extra_meta:
        for k, v in extra_meta.items():
            if isinstance(v, (int, float)):
                payload[f"meta_{k}"] = np.array([v], dtype=np.float64)
    np.savez(buf, **payload)
    comp = zlib.compress(buf.getvalue(), level=9)
    return base64.b64encode(comp).decode("ascii")


def decode_v8_params_b64(b64_str: str) -> np.ndarray:
    """Decode embedded Base64+zlib `.npz` payload back into `z in R^20`."""
    clean = "".join(b64_str.strip().split())
    if not clean:
        return np.zeros(V8_PARAM_DIM, dtype=np.float64)
    raw = zlib.decompress(base64.b64decode(clean.encode("ascii")))
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        z = np.asarray(data["z"], dtype=np.float64).reshape(V8_PARAM_DIM)
    return z


def save_v8_params_npz(path: Path | str, z: np.ndarray, extra_meta: dict[str, Any] | None = None) -> Path:
    """Save `z` and decoded physical parameters to `.npz` file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    vec = np.asarray(z, dtype=np.float64).reshape(V8_PARAM_DIM)
    decoded = decode_v8_latent_vector(vec)
    arrays: dict[str, Any] = {
        "z": vec,
        "param_names": np.array(V8_PARAM_NAMES),
        "param_values": np.array([decoded[n] for n in V8_PARAM_NAMES], dtype=np.float64),
    }
    if extra_meta:
        for k, v in extra_meta.items():
            if isinstance(v, (int, float)):
                arrays[f"meta_{k}"] = np.array([v], dtype=np.float64)
    np.savez(out, **arrays)
    return out


def load_v8_params_npz(path: Path | str) -> np.ndarray:
    """Load `z in R^20` from `.npz` file."""
    with np.load(Path(path), allow_pickle=False) as data:
        return np.asarray(data["z"], dtype=np.float64).reshape(V8_PARAM_DIM)


class BreakthroughV8Policy(BreakthroughV7Policy):
    """V8 CMA-ES Calibrated Geometry-Aware Physics Policy on V7-GraphExact."""

    name = "breakthrough_physics_v8"

    def __init__(
        self,
        building_meta_data: dict[str, Any],
        action_spec: Any = None,
        *,
        latent_z: np.ndarray | list[float] | None = None,
        weights_npz_path: Path | str | None = None,
        weights_b64: str | None = None,
    ) -> None:
        # Resolve initial latent vector `z in R^20`
        if latent_z is not None:
            z_init = np.asarray(latent_z, dtype=np.float64).reshape(V8_PARAM_DIM)
        elif weights_npz_path is not None and Path(weights_npz_path).exists():
            z_init = load_v8_params_npz(weights_npz_path)
        elif weights_b64 is not None and weights_b64.strip():
            z_init = decode_v8_params_b64(weights_b64)
        elif V8_EMBEDDED_PARAMS_B64.strip():
            z_init = decode_v8_params_b64(V8_EMBEDDED_PARAMS_B64)
        else:
            z_init = np.zeros(V8_PARAM_DIM, dtype=np.float64)

        self._v8_is_exact_zero: bool = False
        self._v8_z = np.zeros(V8_PARAM_DIM, dtype=np.float64)
        self._v8_params: dict[str, float] = decode_v8_latent_vector(None)

        # Default V8 decoupled attributes before `super().__init__` calls `self.reset()`
        self.base_margin_heat: float = float(self.BASE_MARGIN)
        self.base_margin_cool: float = float(self.BASE_MARGIN)
        self.precool_bonus_scale: float = 1.0
        self.jit_lead_mult: float = 1.0
        self.precond_steps_offset: float = 2.5

        super().__init__(
            building_meta_data,
            action_spec,
            enable_graph_obs=True,
            enable_bayes_occ=True,
            occ_strict_precision=True,
            enable_per_ahu_jit=False,
            enable_empty_ahu_gate=False,
            enable_convex_preheat=False,
            enable_tank_glide=False,
        )

        self.apply_latent_vector(z_init)
        self.reset()

    def apply_latent_vector(self, z: np.ndarray | list[float] | None) -> dict[str, float]:
        """Apply unconstrained `z in R^20` via smooth `tanh` decoding to all 4 physics groups."""
        if z is None:
            vec = np.zeros(V8_PARAM_DIM, dtype=np.float64)
        else:
            vec = np.asarray(z, dtype=np.float64).reshape(V8_PARAM_DIM).copy()

        self._v8_z = vec
        self._v8_is_exact_zero = bool(np.all(np.abs(vec) <= 1e-12))
        p = decode_v8_latent_vector(vec)
        self._v8_params = p

        # Group 1: Online RC, Envelope & Graph Deconvolution Observer
        self.MASS_RATE = p["MASS_RATE"]
        self.DISTURBANCE_RATE = p["DISTURBANCE_RATE"]
        self.UA_NIGHT_RATE = p["UA_NIGHT_RATE"]
        self.G_INT_W_PER_MK = p["G_INT_W_PER_MK"]
        self.G_EXT_W_PER_MK = p["G_EXT_W_PER_MK"]
        if hasattr(self, "l_int") and hasattr(self, "l_ext"):
            self.g_int_mat = self.G_INT_W_PER_MK * self.l_int
            self.g_int_row = np.sum(self.g_int_mat, axis=1)
            self.g_ext_prior = self.G_EXT_W_PER_MK * self.l_ext

        # Group 2: Decoupled Comfort Margins & Climate-Adaptive Valuation
        self.base_margin_heat = p["BASE_MARGIN_HEAT"]
        self.base_margin_cool = p["BASE_MARGIN_COOL"]
        self.BASE_MARGIN = 0.5 * (self.base_margin_heat + self.base_margin_cool)
        self.MARGIN_SIGMA = p["MARGIN_SIGMA"]
        self.occ_w_scale_cold = p["OCC_W_SCALE_COLD"]
        self.occ_w_scale_hot = p["OCC_W_SCALE_HOT"]
        self.OFF_NEGLECT_REAL_VIOL_K = p["OFF_NEGLECT_REAL_VIOL_K"]

        # Group 3: Graph-Exact Occupancy Departure & Free-Economizer Pre-Cooling
        self.OCC_MAX_SPREAD = p["OCC_MAX_SPREAD"]
        occ_one_low = p["OCC_ONE_LOW"]
        self.OCC_ONE = (occ_one_low, 1.50)
        self.OCC_GRAY = 0.45 if abs(occ_one_low - 0.62) <= 1e-12 else min(0.45, occ_one_low - 0.14)
        self.ZERO_OA_MICRO_K = p["ZERO_OA_MICRO_K"]
        self.precool_bonus_scale = p["PRECOOL_BONUS_SCALE"]

        # Group 4: Pre-Conditioning (JIT), Shared Pump & Boiler Plant
        self.jit_lead_mult = p["JIT_LEAD_SCALE"]
        self.precond_steps_offset = p["PRECOND_STEPS_OFFSET"]
        self.precond_w_scale = p["PRECOND_W_SCALE"]
        self.DESIGN_PUMP_BAR = p["DESIGN_PUMP_BAR"]
        self.HOT_WATER_MIN = p["HOT_WATER_MIN"]

        return p

    def _compute_jit_lead_hours(self, estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow):
        if self._v8_is_exact_zero or abs(self.jit_lead_mult - 1.0) <= 1e-12:
            return super()._compute_jit_lead_hours(
                estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow
            )

        cold_gap = np.maximum(0.0, comfort_low - estimate)
        hot_gap = np.maximum(0.0, estimate - comfort_high)
        max_cold = float(np.max(cold_gap))
        max_hot = float(np.max(hot_gap))
        if max(max_cold, max_hot) <= 0.05:
            return 0.0

        z_steps_heat, z_steps_cool = self._compute_zone_jit_steps(
            estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow
        )
        s_heat = float(np.max(z_steps_heat))
        s_cool = (
            float(min(np.max(z_steps_cool), np.percentile(z_steps_cool, 92) + 1.8))
            if (self.enable_occ_gating and self.nz >= 10)
            else float(np.max(z_steps_cool))
        )
        raw_hours = (max(s_heat, s_cool) / 12.0) * self.lead_scale * self.jit_lead_mult
        return float(np.clip(raw_hours, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))

    def _update_precool_state(self, estimate, c_lo_real, c_hi_real, outside_mean, hour, day, now, engaged, elec_weight):
        super()._update_precool_state(
            estimate, c_lo_real, c_hi_real, outside_mean, hour, day, now, engaged, elec_weight
        )
        if not self._v8_is_exact_zero and abs(self.precool_bonus_scale - 1.0) > 1e-12:
            self.precool_active_bonus *= self.precool_bonus_scale

    def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
        # Fast exact-identity delegation at `z = 0` (guarantees 0.0000% bit-exact V7-GraphExact parity)
        if self._v8_is_exact_zero or (
            abs(self.base_margin_heat - self.base_margin_cool) <= 1e-12
            and abs(self.base_margin_heat - 0.015) <= 1e-12
            and abs(self.precond_steps_offset - 2.5) <= 1e-12
        ):
            return super()._targets(obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count)

        # Decoupled `BASE_MARGIN_HEAT` / `BASE_MARGIN_COOL` + tunable `PRECOND_STEPS_OFFSET`
        self.prewarm_water_target = self.wat_min
        soon = bool(obs[self.soon_col] > 0.5) if self.soon_col is not None else None
        raw_now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)

        wait_to_day_start = self._hours_to_start(hour, day)
        now = raw_now
        if not now and wait_to_day_start <= self.STEP_HOURS + 0.025:
            if soon is True or (soon is None and (day is None or day <= 4)):
                now = True
        elif now and (self.day_end - self.STEP_HOURS - 0.025) <= hour <= self.day_end + 0.03:
            if soon is False:
                now = False
            elif soon is None and hour >= self.day_end - self.STEP_HOURS - 0.01:
                now = False

        if now and not self.was_comfort_mode:
            self.arrival_checked_today = False
            self.had_occ_today = False
            self.early_occ_sampled_today = False
            if self.today_tout_max > 150.0:
                self.daily_tout_max_ewma = 0.75 * self.daily_tout_max_ewma + 0.25 * self.today_tout_max
            self.today_tout_max = -1.0
        self.was_comfort_mode = now

        c_lo_real, c_hi_real = self._live_comfort_bounds(obs, raw_now)
        eff_end = self.day_end - self.STEP_HOURS

        margin_heat = np.clip(
            self.base_margin_heat + self.MARGIN_SIGMA * self.noise,
            self.base_margin_heat,
            max(self.MAX_MARGIN, self.base_margin_heat),
        )
        margin_cool = np.clip(
            self.base_margin_cool + self.MARGIN_SIGMA * self.noise,
            self.base_margin_cool,
            max(self.MAX_MARGIN, self.base_margin_cool),
        )
        if now and 0.0 < (eff_end - hour) <= 0.35:
            coast_frac = max(0.30, (eff_end - hour) / 0.35)
            margin_heat = margin_heat * coast_frac
            margin_cool = margin_cool * coast_frac

        comfort_low = c_lo_real + margin_heat
        comfort_high = c_hi_real - margin_cool
        idle_low = np.full(self.nz, c_lo_real - self.SETBACK_COLD)
        idle_high = np.full(self.nz, c_hi_real + self.SETBACK_WARM)

        if now:
            if hour < self.day_start and wait_to_day_start <= 0.15:
                elapsed = 0.0
            else:
                elapsed = 0.0 if abs(hour - self.day_start) <= 0.04 else (hour - self.day_start) % 24.0

            if not self.early_occ_sampled_today and 0.15 <= elapsed <= 0.30 and count is not None:
                self.early_occ_frac_ewma = 0.75 * self.early_occ_frac_ewma + 0.25 * (count / max(1.0, float(self.nz)))
                self.early_occ_sampled_today = True

            if count is not None and count > 0.0:
                if not self.had_occ_today:
                    self.had_occ_today = True
                    if elapsed < 4.0:
                        self.observed_arrivals.append(max(self.day_start, hour))
                        if len(self.observed_arrivals) > 15:
                            del self.observed_arrivals[0]
                        earliest = float(np.percentile(self.observed_arrivals, 15))
                        self.expected_arrival_hour = float(np.clip(earliest - 0.12, self.day_start, self.day_start + 2.5))
                if not self.arrival_checked_today:
                    late = float(np.max(np.maximum(c_lo_real - estimate, estimate - c_hi_real)))
                    if late > 0.25:
                        self.lead_scale = float(np.clip(self.lead_scale * 1.20, 0.80, 2.25))
                    elif self.precond_ran_today and late < 0.10:
                        self.lead_scale = float(np.clip(self.lead_scale * 0.95, 0.80, 2.25))
                    self.arrival_checked_today = True
                    self.precond_ran_today = False

            if count is not None and count == 0.0 and self.had_occ_today and (self.leaving or elapsed >= 4.0):
                self.ahu_engaged[:] = False
                return idle_low, idle_high, now, False, c_lo_real, c_hi_real

            if raw_now and count is not None and count == 0.0 and not self.had_occ_today:
                if elapsed >= max(0.67, (self.expected_arrival_hour - self.day_start) + 0.50):
                    self.precond_ran_today = False
                    self.ahu_engaged[:] = False
                    return idle_low, idle_high, now, False, c_lo_real, c_hi_real
                if elapsed >= max(0.33, (self.expected_arrival_hour - self.day_start) + 0.20):
                    standby_low = np.full(self.nz, c_lo_real - 0.8)
                    standby_high = np.full(self.nz, c_hi_real + 0.8)
                    need_guard = bool(np.any(estimate < standby_low) or np.any(estimate > standby_high))
                    self.ahu_engaged[:] = need_guard
                    return standby_low, standby_high, now, need_guard, c_lo_real, c_hi_real

            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and self.leaving:
                if self.partial_left.any():
                    outside_mean_t = float(np.mean(z_outside)) if z_outside.size > 0 else 290.0
                    extreme_t = (outside_mean_t > (c_hi_real + 7.0)) or (outside_mean_t < 260.0)
                    p_mult = (0.45 if extreme_t else 0.25) if self.enable_occ_gating else 0.45
                    p_floor = (0.015 if extreme_t else 0.006) if self.enable_occ_gating else 0.015
                    half_low = c_lo_real + np.maximum(p_floor, p_mult * margin_heat)
                    half_high = c_hi_real - np.maximum(p_floor, p_mult * margin_cool)
                    low = np.where(self.partial_left, half_low, low)
                    high = np.where(self.partial_left, half_high, high)

                # Apply V4 + V7-GraphExact strict-precision afternoon release cleanly
                rel_mask = self.v7_released if self.enable_bayes_occ else self.released
                if np.any(rel_mask):
                    low = np.where(rel_mask, c_lo_real - self.OCC_RELEASE_COLD, low)
                    high = np.where(rel_mask, c_hi_real + self.OCC_RELEASE_WARM, high)
                    self.stats["released_zone_steps"] += int(self.released.sum())
                    if self.enable_bayes_occ:
                        self.stats["v7_bayes_released_zone_steps"] += int(np.sum(self.v7_released))

            self.ahu_engaged[:] = True
            return low, high, now, True, c_lo_real, c_hi_real

        # Unoccupied / Eco hours: Just-in-Time pre-conditioning with tunable `precond_steps_offset`
        if soon is not None and wait_to_day_start <= 0.96 and not soon:
            self.ahu_engaged[:] = False
            return idle_low, idle_high, now, False, c_lo_real, c_hi_real

        wait = wait_to_day_start + max(0.0, self.expected_arrival_hour - self.day_start)
        pre_target_low = comfort_low
        lead = self._compute_jit_lead_hours(estimate, pre_target_low, comfort_high, mass_now, z_outside, max_flow)
        if lead > 0.0 and wait <= lead:
            self.precond_ran_today = True
            self.ahu_engaged[:] = True
            steps_left = max(1.0, wait * 12.0 - self.precond_steps_offset)
            low = np.where(estimate < pre_target_low, estimate + (pre_target_low - estimate) / steps_left, pre_target_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, pre_target_low), np.maximum(high, comfort_high), now, True, c_lo_real, c_hi_real

        cold_gaps = np.maximum(0.0, pre_target_low - estimate)
        max_cold_gap = float(np.max(cold_gaps))
        mean_cold_gap = float(np.mean(cold_gaps))
        if 0.0 < lead < 1.35 and max_cold_gap > 3.5 and mean_cold_gap > 1.6 and wait <= lead + 0.30:
            desired_tank = float(np.clip(324.0 + 1.8 * max_cold_gap, 328.0, 340.0))
            if water < desired_tank - 1.0:
                tank_warmup_hours = ((desired_tank - water) / 2.5) / 12.0
                if wait <= lead + min(0.30, tank_warmup_hours):
                    self.prewarm_water_target = desired_tank

        self.ahu_engaged[:] = False
        return idle_low, idle_high, now, False, c_lo_real, c_hi_real
