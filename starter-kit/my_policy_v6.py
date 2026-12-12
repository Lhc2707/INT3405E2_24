"""Breakthrough Physics V6 Policy (`my_policy_v6.py`).

Cleanly subclasses `BreakthroughV4Policy` (`my_policy_v4.py`) without modifying any
V4 or V5 files, introducing 4 independently toggleable physics modules on top of
`V4-Core` (`enable_gen_fix=True, enable_pump_boiler_u=True, enable_precool=True,
enable_occ_gating=False`):

1. Module A (`enable_duty_cycle`):
   Synchronized Deep Thermal-Battery Duty-Cycling during cold-weather heating
   (`mode == 1`, `back - outside >= 12 K`, `run == 1`) — charges zone air + slab
   proportionally to per-zone cooling drift so the AHU can stay OFF for `2..5+`
   subsequent steps (`air_flow_rate = 0`), eliminating the mandatory 30% outdoor
   air thermal tax and fan baseline power during OFF intervals.

2. Module B (`enable_per_ahu_jit`):
   Per-AHU Just-in-Time pre-conditioning (`ahu_engaged[a]`) + tighter late-heating
   trajectory (`g_eff = 0.72 * AIR_WK * max_flow`, `steps_left = wait*12 - 0.8`)
   + moderated unoccupied pseudo-comfort weight (`0.55x` clamped to `[11.5k, 24k]`)
   to prevent premature `350 K` boiler boosts and idle-wing pre-heating waste.

3. Module C (`enable_eod_coast`):
   End-of-day thermal coast-down (`0 < rem <= 0.55h` smooth band relaxation up to
   `0.24 K` cold / `0.22 K` hot, linear comfort weight taper `1.0 -> 0.35`,
   `off_neglect` suppression for `rem <= 0.40h`, and expanded `0.85h/0.95h`
   `1.5 m^3` hot-water tank heat harvest).

4. Module D (`enable_tou_precool`):
   TOU Price + Carbon + Outdoor-Air COP Arbitrage morning pre-cooling
   (`06:00 <= hour < 11:45`, `p <= 560 Pa`) when afternoon peak `13:00-18:00`
   effective cooling electricity weight exceeds current weight by `>= 1.18x`.
"""

from __future__ import annotations

import math
import numpy as np

from my_policy_v4 import BreakthroughV4Policy


class BreakthroughV6Policy(BreakthroughV4Policy):
    name = "breakthrough_physics_v6"

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        *,
        # Base V4-Core flags (default to V4-Core winner configuration)
        enable_gen_fix: bool = True,
        enable_pump_boiler_u: bool = True,
        enable_precool: bool = True,
        enable_occ_gating: bool = False,
        # V6 modular flags (each independently toggleable)
        enable_duty_cycle: bool = False,
        enable_per_ahu_jit: bool = False,
        enable_eod_coast: bool = False,
        enable_tou_precool: bool = False,
        # Tunable Module A (Duty-Cycle) hyperparameters
        pulse_min_delta_k: float = 12.0,
        pulse_max_steps: float = 5.5,
        pulse_max_k: float = 1.45,
        pulse_weight_mult: float = 3.8,
        pulse_max_p: float = 1000.0,
        pulse_lock_airflow: bool = False,
        # Tunable Module B (Per-AHU JIT) hyperparameters
        jit_g_eff_mult: float = 0.72,
        jit_heat_base_steps: float = 1.8,
        jit_heat_slope: float = 1.22,
        jit_cool_base_steps: float = 1.6,
        jit_cool_slope: float = 1.15,
        jit_step_buffer: float = 0.8,
        jit_unocc_w_mult: float = 0.55,
        jit_unocc_w_floor: float = 11500.0,
        jit_unocc_w_ceil: float = 24000.0,
        jit_per_ahu_scale: bool = False,
        jit_heat_only: bool = False,
        jit_min_lead_ratio: float = 0.0,
        # Tunable Module C (End-of-Day Coast & Tank Harvest) hyperparameters
        eod_rem_window: float = 0.55,
        eod_relax_lo_k: float = 0.24,
        eod_relax_hi_k: float = 0.22,
        eod_w_floor: float = 0.35,
        eod_off_neglect_rem: float = 0.40,
        eod_harvest_win_cold: float = 0.85,
        eod_harvest_win_mild: float = 0.95,
        eod_harvest_safety_cold: float = 1.22,
        eod_harvest_safety_mild: float = 1.12,
        # Tunable Module D (TOU Arbitrage Pre-Cool) hyperparameters
        tou_precool_ratio_thresh: float = 1.18,
        tou_precool_max_p: float = 560.0,
        tou_precool_shift_max: float = 0.95,
        tou_precool_eta: float = 0.96,
    ):
        self.enable_duty_cycle = bool(enable_duty_cycle)
        self.enable_per_ahu_jit = bool(enable_per_ahu_jit)
        self.enable_eod_coast = bool(enable_eod_coast)
        self.enable_tou_precool = bool(enable_tou_precool)

        self.pulse_min_delta_k = float(pulse_min_delta_k)
        self.pulse_max_steps = float(pulse_max_steps)
        self.pulse_max_k = float(pulse_max_k)
        self.pulse_weight_mult = float(pulse_weight_mult)
        self.pulse_max_p = float(pulse_max_p)
        self.pulse_lock_airflow = bool(pulse_lock_airflow)

        self.jit_g_eff_mult = float(jit_g_eff_mult)
        self.jit_heat_base_steps = float(jit_heat_base_steps)
        self.jit_heat_slope = float(jit_heat_slope)
        self.jit_cool_base_steps = float(jit_cool_base_steps)
        self.jit_cool_slope = float(jit_cool_slope)
        self.jit_step_buffer = float(jit_step_buffer)
        self.jit_unocc_w_mult = float(jit_unocc_w_mult)
        self.jit_unocc_w_floor = float(jit_unocc_w_floor)
        self.jit_unocc_w_ceil = float(jit_unocc_w_ceil)
        self.jit_per_ahu_scale = bool(jit_per_ahu_scale)
        self.jit_heat_only = bool(jit_heat_only)
        self.jit_min_lead_ratio = float(jit_min_lead_ratio)

        self.eod_rem_window = float(eod_rem_window)
        self.eod_relax_lo_k = float(eod_relax_lo_k)
        self.eod_relax_hi_k = float(eod_relax_hi_k)
        self.eod_w_floor = float(eod_w_floor)
        self.eod_off_neglect_rem = float(eod_off_neglect_rem)
        self.eod_harvest_win_cold = float(eod_harvest_win_cold)
        self.eod_harvest_win_mild = float(eod_harvest_win_mild)
        self.eod_harvest_safety_cold = float(eod_harvest_safety_cold)
        self.eod_harvest_safety_mild = float(eod_harvest_safety_mild)

        self.tou_precool_ratio_thresh = float(tou_precool_ratio_thresh)
        self.tou_precool_max_p = float(tou_precool_max_p)
        self.tou_precool_shift_max = float(tou_precool_shift_max)
        self.tou_precool_eta = float(tou_precool_eta)

        super().__init__(
            building_meta_data,
            action_spec,
            enable_gen_fix=enable_gen_fix,
            enable_pump_boiler_u=enable_pump_boiler_u,
            enable_precool=enable_precool,
            enable_occ_gating=enable_occ_gating,
        )

    def reset(self):
        super().reset()
        na = max(1, getattr(self, "na", 1))
        self.ahu_engaged = np.zeros(na, dtype=bool)
        self.ahu_lead_scale = np.ones(na, dtype=np.float64)
        self.ahu_precond_ran_today = np.zeros(na, dtype=bool)
        self.precool_is_tou = False
        self._pump_eff_low = None
        self._pump_eff_w = None

        self.stats["v6_duty_pulse_steps"] = 0
        self.stats["v6_jit_ahu_saved_steps"] = 0
        self.stats["v6_eod_coast_steps"] = 0
        self.stats["v6_tou_precool_steps"] = 0

    def _zone_comfort_weights(self, hour, day, now, count, comfort_base_per_ahu, outside_mean, c_hi_real):
        # Module B: Moderated unoccupied pseudo-comfort weight (`w * 0.55` in `[11500, 24000]`)
        if self.enable_per_ahu_jit and (not now or count is None or count <= 0.0):
            tie_tot = self.coupling + (self.ua if self.enable_pump_boiler_u else 0.0)
            gamma = 1.0 / (1.0 + self.gain * tie_tot)
            eff_end = self.day_end - self.STEP_HOURS
            steps_rem = max(1.2, (eff_end - hour) * 12.0 + 1.0) if now else 12.0
            h_eff = min(float(steps_rem), 13.0)
            horizon_mult = np.clip(
                (1.0 - np.power(gamma, h_eff)) / np.maximum(1.0 - gamma, 1e-4),
                1.05,
                2.65,
            )
            cold_sat = 1.12 if outside_mean < 255.0 else 1.0
            raw_w = comfort_base_per_ahu * (self.na / max(1.0, float(self.nz))) * horizon_mult * cold_sat
            return np.clip(self.jit_unocc_w_mult * raw_w, self.jit_unocc_w_floor, self.jit_unocc_w_ceil)

        w = super()._zone_comfort_weights(hour, day, now, count, comfort_base_per_ahu, outside_mean, c_hi_real)

        # Module C: Linearly taper occupied comfort weights from 1.0 -> 0.35 over final 0.50h
        if self.enable_eod_coast and now and count is not None and count > 0.0:
            eff_end = self.day_end - self.STEP_HOURS
            rem = eff_end - hour
            if 0.0 < rem <= 0.50:
                eod_mult = self.eod_w_floor + (1.0 - self.eod_w_floor) * float(np.clip(rem / 0.50, 0.0, 1.0))
                gone = (self.released | self.single_zone_released) if self.enable_occ_gating else self.released
                w = np.where(~gone, w * eod_mult, w)

        return w

    def _update_precool_state(self, estimate, c_lo_real, c_hi_real, outside_mean, hour, day, now, engaged, elec_weight):
        self.precool_is_tou = False
        super()._update_precool_state(
            estimate, c_lo_real, c_hi_real, outside_mean, hour, day, now, engaged, elec_weight
        )
        if not self.enable_tou_precool:
            return
        if self.precool_target_shift > 0.05:
            # V4 zero-chiller free economizer already activated
            return
        if not self.enable_precool or not now or not engaged:
            return
        if day is not None and day >= 5:
            return
        if not (6.00 <= hour < 11.75):  # 06:00 <= hour < 11:45
            return

        min_cool_sig = max(1400.0, 28.0 * float(self.nz))
        is_cool_regime = (
            (self.recent_cool_ewma >= min_cool_sig and self.recent_cool_ewma >= 3.5 * self.recent_heat_ewma)
            or (outside_mean >= c_hi_real + 1.5 and self.recent_heat_ewma < 200.0)
        )
        if not is_cool_regime:
            return
        if float(np.min(estimate)) <= c_lo_real + 0.90 or float(np.mean(estimate)) <= c_hi_real - 0.85:
            return

        # Compare afternoon peak 13:00-18:00 effective cooling electricity weight (TOU + Carbon + 30% OA COP load) vs now
        peak_hours = (13.0, 14.0, 15.0, 16.0, 17.0)
        peak_ew_raw = sum(self._reward_rates(ph, day)[0] for ph in peak_hours) / float(len(peak_hours))
        t_out_peak = max(self.daily_tout_max_ewma, outside_mean + 2.0)
        oa_pen_now = 1.0 + 0.30 * max(0.0, outside_mean - c_hi_real) / 10.0
        oa_pen_peak = 1.0 + 0.30 * max(0.0, t_out_peak - c_hi_real) / 10.0
        eff_peak_elec_w = peak_ew_raw * (oa_pen_peak / max(oa_pen_now, 1.0))

        ratio = eff_peak_elec_w / max(elec_weight, 1e-9)
        if ratio >= self.tou_precool_ratio_thresh:
            self.precool_is_tou = True
            # Scale shift smoothly in [0.35, tou_precool_shift_max] with arbitrage ratio & remaining band headroom
            raw_shift = 0.35 + 1.60 * (ratio - self.tou_precool_ratio_thresh)
            max_safe_shift = max(0.35, min(self.tou_precool_shift_max, float(np.min(estimate)) - (c_lo_real + 0.65)))
            self.precool_target_shift = float(np.clip(raw_shift, 0.35, max_safe_shift))
            self.precool_active_bonus = (
                self.tou_precool_eta
                * (eff_peak_elec_w / self.COOLING_COP)
                * (self.ZONE_J_PER_M2K * 1.22 / self.STEP_SECONDS)
            )

    def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
        if not self.enable_per_ahu_jit and not self.enable_eod_coast:
            low, high, now, engaged, c_lo_real, c_hi_real = super()._targets(
                obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count
            )
            self.ahu_engaged[:] = bool(engaged)
            return low, high, now, engaged, c_lo_real, c_hi_real

        # Run base `_targets` when `now` is True, or handle per-AHU JIT when `not now`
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

        if now:
            if not self.was_comfort_mode:
                pass
            # Per-AHU arrival lead_scale adaptation (prevents 1 late AHU from inflating lead_scale on already-warm AHUs!)
            if (
                self.enable_per_ahu_jit
                and self.jit_per_ahu_scale
                and (not self.was_comfort_mode or not self.arrival_checked_today)
                and count is not None
                and count > 0.0
            ):
                if not self.was_comfort_mode or not self.arrival_checked_today:
                    c_lo_chk, c_hi_chk = self._live_comfort_bounds(obs, raw_now)
                    for a, grp in enumerate(self.members):
                        if not grp.size:
                            continue
                        late_a = float(np.max(np.maximum(c_lo_chk - estimate[grp], estimate[grp] - c_hi_chk)))
                        if late_a > 0.25:
                            self.ahu_lead_scale[a] = float(np.clip(self.ahu_lead_scale[a] * 1.18, 0.70, 2.25))
                        elif self.ahu_precond_ran_today[a] and late_a < 0.10:
                            self.ahu_lead_scale[a] = float(np.clip(self.ahu_lead_scale[a] * 0.94, 0.70, 2.25))
                    self.ahu_precond_ran_today[:] = False

            low, high, now_out, engaged, c_lo_real, c_hi_real = super()._targets(
                obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count
            )
            self.ahu_engaged[:] = bool(engaged)

            # Module C: Smooth end-of-day band coast-down when `0 < rem <= eod_rem_window`
            eff_end = self.day_end - self.STEP_HOURS
            rem = eff_end - hour
            if self.enable_eod_coast and engaged and 0.0 < rem <= self.eod_rem_window:
                outside_mean_t = float(np.mean(z_outside)) if z_outside.size > 0 else 290.0
                frac_eod = float(np.clip((self.eod_rem_window - rem) / max(self.eod_rem_window, 1e-6), 0.0, 1.0))
                margin_base = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
                if 0.0 < rem <= 0.35:
                    margin_base = margin_base * max(0.30, rem / 0.35)
                trim_m = frac_eod * margin_base

                relax_lo = 0.0
                if outside_mean_t < c_lo_real - 8.0:
                    cold_sev = float(np.clip((c_lo_real - 6.0 - outside_mean_t) / 12.0, 0.35, 1.0))
                    relax_lo = self.eod_relax_lo_k * cold_sev * frac_eod

                relax_hi = 0.0
                if outside_mean_t > c_hi_real + 4.0:
                    hot_sev = float(np.clip((outside_mean_t - (c_hi_real + 2.0)) / 8.0, 0.35, 1.0))
                    relax_hi = self.eod_relax_hi_k * hot_sev * frac_eod

                gone = (self.released | self.single_zone_released) if self.enable_occ_gating else self.released
                act_z = ~gone
                low = np.where(act_z, np.minimum(low, low - trim_m - relax_lo), low)
                high = np.where(act_z, np.maximum(high, high + trim_m + relax_hi), high)
                self.stats["v6_eod_coast_steps"] += 1

            return low, high, now_out, engaged, c_lo_real, c_hi_real

        # `not now` branch: if `enable_per_ahu_jit` is False, delegate 100% to V4
        if not self.enable_per_ahu_jit:
            low, high, now_out, engaged, c_lo_real, c_hi_real = super()._targets(
                obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count
            )
            self.ahu_engaged[:] = bool(engaged)
            return low, high, now_out, engaged, c_lo_real, c_hi_real

        # Module B (`enable_per_ahu_jit=True` & `not now`): Per-AHU JIT Pre-conditioning
        self.was_comfort_mode = False
        c_lo_real, c_hi_real = self._live_comfort_bounds(obs, raw_now)
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        comfort_low = c_lo_real + margin
        comfort_high = c_hi_real - margin
        idle_low = np.full(self.nz, c_lo_real - self.SETBACK_COLD)
        idle_high = np.full(self.nz, c_hi_real + self.SETBACK_WARM)

        if soon is not None and wait_to_day_start <= 0.96 and not soon:
            self.ahu_engaged[:] = False
            return idle_low, idle_high, now, False, c_lo_real, c_hi_real

        wait = wait_to_day_start + max(0.0, self.expected_arrival_hour - self.day_start)
        pre_target_low = comfort_low

        cold_gap = np.maximum(0.0, pre_target_low - estimate)
        hot_gap = np.maximum(0.0, estimate - comfort_high)

        g_eff = self.jit_g_eff_mult * self.AIR_WK * max_flow
        tie_tot = self.coupling + (self.ua if self.enable_pump_boiler_u else 0.0)

        t_mid_heat = 0.5 * (estimate + pre_target_low)
        env_heat = (self.ua * (z_outside - t_mid_heat)) if self.enable_pump_boiler_u else 0.0
        q_heat = np.maximum(
            260.0,
            g_eff * np.maximum(306.5 - t_mid_heat, 4.0) + self.load + env_heat + self.coupling * (mass_now - t_mid_heat),
        )
        dt_heat = (self.gain * q_heat) / (1.0 + self.gain * (g_eff + tie_tot))
        z_steps_heat = np.where(
            cold_gap > 0.05,
            self.jit_heat_base_steps + self.jit_heat_slope * cold_gap / np.maximum(dt_heat, 0.24),
            0.0,
        )

        t_mid_cool = 0.5 * (estimate + comfort_high)
        env_cool = (self.ua * (z_outside - t_mid_cool)) if self.enable_pump_boiler_u else 0.0
        q_cool = np.maximum(
            260.0,
            g_eff * np.maximum(t_mid_cool - 285.5, 3.0) - self.load - env_cool - self.coupling * (mass_now - t_mid_cool),
        )
        dt_cool = (self.gain * q_cool) / (1.0 + self.gain * (g_eff + tie_tot))
        z_steps_cool = np.where(
            hot_gap > 0.05,
            self.jit_cool_base_steps + self.jit_cool_slope * hot_gap / np.maximum(dt_cool, 0.24),
            0.0,
        )

        # If cooling dominates and `jit_heat_only=True`, delegate 100% to V4 building-wide pre-cool
        if self.jit_heat_only and float(np.max(hot_gap)) > float(np.max(cold_gap)) and float(np.max(cold_gap)) <= 0.25:
            low, high, now_out, engaged, c_lo_real, c_hi_real = super()._targets(
                obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count
            )
            self.ahu_engaged[:] = bool(engaged)
            return low, high, now_out, engaged, c_lo_real, c_hi_real

        # Reference building-wide V4 lead (solely to count saved AHU pre-conditioning steps)
        v4_lead = super()._compute_jit_lead_hours(
            estimate, pre_target_low, comfort_high, mass_now, z_outside, max_flow
        )

        out_low = idle_low.copy()
        out_high = idle_high.copy()
        self.ahu_engaged[:] = False
        steps_left = max(1.0, wait * 12.0 - self.jit_step_buffer)
        raw_leads = np.zeros(self.na, dtype=np.float64)

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            max_cg_a = float(np.max(cold_gap[group]))
            max_hg_a = float(np.max(hot_gap[group]))
            if max(max_cg_a, max_hg_a) <= 0.05:
                lead_a = 0.0
            else:
                s_heat_a = float(np.max(z_steps_heat[group]))
                s_cool_a = float(np.max(z_steps_cool[group]))
                scale_a = float(self.ahu_lead_scale[a]) if self.jit_per_ahu_scale else float(self.lead_scale)
                raw_h_a = (max(s_heat_a, s_cool_a) / 12.0) * scale_a
                lead_a = float(np.clip(raw_h_a, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))
            raw_leads[a] = lead_a

        max_lead_a = float(np.max(raw_leads)) if raw_leads.size > 0 else 0.0
        min_coupled_lead = self.jit_min_lead_ratio * max_lead_a if (self.na <= 3 and max_lead_a > 0.0) else 0.0

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            lead_a = max(float(raw_leads[a]), min_coupled_lead) if raw_leads[a] > 0.0 else 0.0
            if lead_a > 0.0 and wait <= lead_a:
                self.ahu_engaged[a] = True
                self.ahu_precond_ran_today[a] = True
                lo_g = np.where(
                    estimate[group] < pre_target_low[group],
                    estimate[group] + (pre_target_low[group] - estimate[group]) / steps_left,
                    pre_target_low[group],
                )
                hi_g = np.where(
                    estimate[group] > comfort_high[group],
                    estimate[group] - (estimate[group] - comfort_high[group]) / steps_left,
                    comfort_high[group],
                )
                out_low[group] = np.minimum(lo_g, pre_target_low[group])
                out_high[group] = np.maximum(hi_g, comfort_high[group])

        if v4_lead > 0.0 and wait <= v4_lead:
            self.stats["v6_jit_ahu_saved_steps"] += int(np.sum(~self.ahu_engaged))

        any_engaged = bool(np.any(self.ahu_engaged))
        if any_engaged:
            self.precond_ran_today = True
            return out_low, out_high, now, True, c_lo_real, c_hi_real

        max_cold_gap = float(np.max(cold_gap))
        mean_cold_gap = float(np.mean(cold_gap))
        if 0.0 < max_lead_a < 1.35 and max_cold_gap > 3.5 and mean_cold_gap > 1.6 and wait <= max_lead_a + 0.30:
            desired_tank = float(np.clip(324.0 + 1.8 * max_cold_gap, 328.0, 340.0))
            if water < desired_tank - 1.0:
                tank_warmup_hours = ((desired_tank - water) / 2.5) / 12.0
                if wait <= max_lead_a + min(0.30, tank_warmup_hours):
                    self.prewarm_water_target = desired_tank

        return idle_low, idle_high, now, False, c_lo_real, c_hi_real

    def _eval_grid_mode(
        self,
        p,
        s,
        r,
        temp,
        low,
        high,
        gain,
        tie,
        pull,
        need_low,
        need_high,
        back,
        outside,
        water,
        max_flow,
        elec_weight,
        w_comfort_group,
        active_group,
        mode=0,
    ):
        if not (self.enable_tou_precool and self.precool_is_tou):
            return super()._eval_grid_mode(
                p, s, r, temp, low, high, gain, tie, pull, need_low, need_high,
                back, outside, water, max_flow, elec_weight, w_comfort_group, active_group, mode=mode,
            )

        # Module D (`precool_is_tou=True`): Allow mechanical + economizer TOU pre-cooling up to `p <= tou_precool_max_p`
        mixed = r * back + (1.0 - r) * outside
        supply = mixed[:, None] if mode == 1 else np.minimum(s, mixed)[:, None]
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        if mode != -1:
            hot = min(self.DISCHARGE_LIMIT, water)
            heat = least * (supply - lo) < nl
            span = np.maximum(hot - lo, 0.5)
            water_cap = self.COIL_WK * math.sqrt(self.dp_max) * np.maximum(water - supply, 0.0)
            useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
            g_heat = np.clip(np.maximum(least, nl / span), least, np.minimum(full, useful))
            warm_air = supply > lo + 0.5
            g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
            g_heat = np.where(warm_air, g_warm, g_heat)
            coil = np.clip(
                nl + g_heat * (lo - supply),
                0.0,
                np.minimum(g_heat * np.maximum(hot - supply, 0.0), water_cap),
            )
            coil = np.where(heat, coil, 0.0)
        else:
            heat = np.zeros_like(full, dtype=bool)
            g_heat = least
            coil = np.zeros_like(full)

        if mode != 1:
            tou_low_p = p <= self.tou_precool_max_p
            if self.precool_target_shift > 0.05:
                hi_pc = np.where(
                    tou_low_p[:, None] & active_group[None, :],
                    np.maximum(lo + 0.65, hi - self.precool_target_shift),
                    hi,
                )
                nh_pc = (hi_pc - temp[None, :]) / gain[None, :] + tie[None, :] * hi_pc - pull[None, :]
            else:
                hi_pc = hi
                nh_pc = nh

            cool = least * (supply - hi_pc) > nh_pc
            if self.enable_gen_fix:
                g_cool = np.where(
                    supply < hi_pc - 0.08,
                    np.clip(-nh_pc / np.maximum(hi_pc - supply, 0.08), least, full),
                    least,
                )
            else:
                g_cool = np.where(
                    supply < hi_pc - 0.3,
                    np.clip(-nh_pc / np.maximum(hi_pc - supply, 0.3), least, full),
                    np.where(supply < temp[None, :], full, least),
                )
        else:
            tou_low_p = np.zeros(p.shape[0], dtype=bool)
            cool = np.zeros_like(full, dtype=bool)
            g_cool = least

        conductance = np.where(heat, g_heat, np.where(cool, g_cool, least))

        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        miss_eff = np.where(miss <= 5.0, miss, 5.0 + 0.2 * (miss - 5.0) ** 2)

        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = (
            np.zeros_like(fan)
            if mode == 1
            else (air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP)
        )
        if mode != -1:
            lift_c = np.maximum(water - supply, 1.0)
            want_c = coil / (self.COIL_WK * lift_c)
            p_req = np.clip(np.max(want_c, axis=1) ** 2, 0.0, self.dp_max)
            pump = self.PUMP_W_COEFF * p_req * np.sum(want_c, axis=1)
            coil_sum = coil.sum(axis=1)
        else:
            pump = np.zeros_like(fan)
            coil_sum = np.zeros_like(fan)

        comfort_cost = miss_eff @ w_comfort_group
        cost = elec_weight * (fan + chiller + pump) + coil_sum + comfort_cost

        if mode != 1 and self.precool_target_shift > 0.05 and self.precool_active_bonus > 0.0:
            safe_tou = tou_low_p & (np.max(miss, axis=1) <= 0.01)
            if np.any(safe_tou):
                hi_floor = np.maximum(lo + 0.65, hi - self.precool_target_shift)
                stored_k = np.clip(hi - np.maximum(after, hi_floor), 0.0, self.precool_target_shift)
                z_cap_weight = np.where(active_group, self.area[self._cur_group] * self.precool_active_bonus, 0.0)
                cost = cost - np.where(safe_tou, stored_k @ z_cap_weight, 0.0)

        best = int(np.argmin(cost))
        return (
            best,
            float(cost[best]),
            full[best],
            conductance[best],
            float(supply[best, 0]),
            coil[best],
            float(miss[best].sum()),
            float(chiller[best]),
            after[best],
        )

    def _dispatch(
        self,
        group,
        temp,
        low,
        high,
        load,
        mass,
        outside,
        water,
        max_flow,
        engaged,
        elec_weight,
        w_comfort_group,
        hour,
        day,
        now,
        soon,
        c_lo_real,
        c_hi_real,
        count,
    ):
        if not (self.enable_duty_cycle or self.enable_eod_coast or self.enable_tou_precool):
            return super()._dispatch(
                group, temp, low, high, load, mass, outside, water, max_flow,
                engaged, elec_weight, w_comfort_group, hour, day, now, soon,
                c_lo_real, c_hi_real, count,
            )

        self._cur_group = group
        gain = self.gain[group]
        ua_g = self.ua[group] if self.enable_pump_boiler_u else 0.0
        tie = self.coupling[group] + ua_g
        pull = load + self.coupling[group] * mass + ua_g * outside
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)

        miss_lo_off = np.maximum(low - floating, 0.0)
        miss_hi_off = np.maximum(floating - high, 0.0)
        miss_off = miss_lo_off + miss_hi_off
        cost_off_heat = float(np.dot(
            np.where(miss_lo_off <= 5.0, miss_lo_off, 5.0 + 0.2 * (miss_lo_off - 5.0) ** 2),
            w_comfort_group,
        ))
        cost_off_cool = float(np.dot(
            np.where(miss_hi_off <= 5.0, miss_hi_off, 5.0 + 0.2 * (miss_hi_off - 5.0) ** 2),
            w_comfort_group,
        ))
        cost_off = cost_off_heat + cost_off_cool

        gone_group = ((self.released | self.single_zone_released)[group]) if self.enable_occ_gating else self.released[group]
        active_group = (~gone_group) if now else np.ones(group.size, dtype=bool)
        can_precool_from_off = False
        oa_precool_ok = (
            True
            if (self.enable_tou_precool and self.precool_is_tou)
            else (outside <= c_hi_real - 5.0)
        )
        mean_fl_thresh = (
            (c_hi_real - self.precool_target_shift + 0.15)
            if (self.enable_tou_precool and self.precool_is_tou)
            else (c_hi_real - 0.45)
        )
        if (
            self.precool_target_shift > 0.05
            and self.precool_active_bonus > 0.0
            and np.any(active_group)
            and oa_precool_ok
            and float(np.mean(floating[active_group])) >= mean_fl_thresh
        ):
            hi_floor_off = np.maximum(low + 0.65, high - self.precool_target_shift)
            can_precool_from_off = True
            stored_off = np.clip(high - np.maximum(floating, hi_floor_off), 0.0, self.precool_target_shift)
            z_cap_w = np.where(active_group, self.area[group] * self.precool_active_bonus, 0.0)
            cost_off = cost_off - float(np.dot(stored_off, z_cap_w))

        off = {
            "run": 0,
            "pressure": 0.0,
            "setpoint": self.sat_max,
            "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR),
            "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()),
            "chiller_w": 0.0,
        }

        if not engaged:
            nf = self._night_flush_plan(group, temp, load, mass, outside, max_flow, hour, day, now, soon, c_lo_real, c_hi_real)
            return nf if nf is not None else off

        if cost_off <= 0.0 and not can_precool_from_off:
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        if now and np.any(active_group):
            real_lo_off = float(np.max(np.maximum(c_lo_real - floating[active_group], 0.0)))
            real_hi_off = float(np.max(np.maximum(floating[active_group] - c_hi_real, 0.0)))
            mild_econ_mixed = (
                286.0 <= outside <= (c_hi_real - 2.2)
                and float(np.max(floating[active_group])) >= (c_hi_real - 0.45)
                and cost_off_heat > 0.0
            )
            if can_precool_from_off and cost_off_heat <= 0.0:
                chosen_mode = -1
            elif mild_econ_mixed or (real_lo_off > self.SIMCR_OPPOSITE_CRITICAL_K and real_hi_off > self.SIMCR_OPPOSITE_CRITICAL_K):
                chosen_mode = 0
            elif cost_off_heat >= cost_off_cool:
                chosen_mode = 1
            else:
                chosen_mode = -1
        else:
            chosen_mode = 0

        best = self._search_mode(
            temp, low, high, gain, tie, pull, need_low, need_high,
            back, outside, water, max_flow, elec_weight, w_comfort_group, active_group, mode=chosen_mode,
        )

        if now and chosen_mode != 0 and np.any(active_group):
            after_act = best[10][active_group]
            opp_viol = (
                float(np.max(np.maximum(after_act - c_hi_real, 0.0)))
                if chosen_mode == 1
                else float(np.max(np.maximum(c_lo_real - after_act, 0.0)))
            )
            if opp_viol > self.SIMCR_OPPOSITE_CRITICAL_K:
                best = self._search_mode(
                    temp, low, high, gain, tie, pull, need_low, need_high,
                    back, outside, water, max_flow, elec_weight, w_comfort_group, active_group, mode=0,
                )
                chosen_mode = 0
                self.stats["mode_sep_mixed_fallback_steps"] += 1

        (
            best_cost, best_p, best_s, best_r,
            best_full, best_cond, best_sup, best_coil, best_miss, best_chill, best_after,
        ) = best

        eff_end = self.day_end - self.STEP_HOURS
        rem = max(0.0, eff_end - hour) if now else 0.0

        # AHU-OFF gating vs occupancy-weighted anti-neglect guard
        if cost_off <= best_cost:
            if now and np.any(active_group):
                # Module C: Disable forced `off_neglect` turn-on during final `rem <= 0.40h` coast-down
                if self.enable_eod_coast and rem <= self.eod_off_neglect_rem:
                    return off

                if self.enable_occ_gating:
                    sparse_bldg = (count is not None) and (float(count) <= 0.35 * float(self.nz))
                    likely_occ = active_group & (self.occ_est[group] >= 0.22)
                    check_mask = likely_occ if (sparse_bldg and np.any(likely_occ)) else active_group
                    viol_thresh = self.OFF_NEGLECT_REAL_VIOL_K if np.any(likely_occ) else (0.34 if sparse_bldg else self.OFF_NEGLECT_REAL_VIOL_K)
                else:
                    check_mask = active_group
                    viol_thresh = self.OFF_NEGLECT_REAL_VIOL_K

                max_real_viol_off = float(np.max(np.maximum(
                    c_lo_real - floating[check_mask],
                    floating[check_mask] - c_hi_real,
                )))
                max_real_viol_on = float(np.max(np.maximum(
                    c_lo_real - best_after[check_mask],
                    best_after[check_mask] - c_hi_real,
                )))
                if (
                    max_real_viol_off > viol_thresh
                    and max_real_viol_on < max_real_viol_off - 0.08
                    and best_cost < 1.35 * max(cost_off, 1.0)
                ):
                    self.stats["off_neglect_saved_steps"] += 1
                else:
                    return off
            else:
                return off

        if self.precool_target_shift > 0.05 and chosen_mode != 1:
            self.stats["precool_ahu_steps"] += 1
            if self.enable_tou_precool and self.precool_is_tou:
                self.stats["v6_tou_precool_steps"] += 1

        # Module A (`enable_duty_cycle=True`) vs V4 `Zero-OA-Tax Floor Micro Co-Heating` (`False`)
        if self.enable_duty_cycle:
            if (
                now
                and chosen_mode == 1
                and best_chill <= 1.0
                and rem >= 0.45
                and (back - outside) >= self.pulse_min_delta_k
                and water > best_sup + 4.0
            ):
                drift = np.maximum(0.0, temp - floating)
                taper_p = float(np.clip((rem - 0.40) / 1.10, 0.0, 1.0))
                if taper_p > 0.01:
                    target_off = float(np.clip(
                        2.0 + 0.075 * max(0.0, back - outside - 12.0),
                        2.0,
                        self.pulse_max_steps,
                    ))
                    charge_z = np.clip(target_off * drift, 0.25, self.pulse_max_k) * taper_p
                    occ_ok = (self.occ_est[group] >= 0.18) if self.enable_occ_gating else True
                    cand_p = active_group & occ_ok & (drift > 0.005)
                    if np.any(cand_p):
                        low_pulse = np.where(cand_p, np.minimum(high - 0.30, low + charge_z), low)
                        stiff_w = self.pulse_weight_mult * ((1.0 / gain) + tie)
                        w_pulse = np.where(
                            temp < low,
                            w_comfort_group,
                            np.minimum(w_comfort_group, stiff_w),
                        )
                        if self.pulse_lock_airflow:
                            # Zero-Extra-OA-Tax coil-only charging: lock `best_p` & `best_cond` (0 extra fan/OA!),
                            # bank extra hydronic coil heat up to `DISCHARGE_LIMIT` & safe pump bar ceiling.
                            hot = min(self.DISCHARGE_LIMIT, water)
                            discharge_cap = best_cond * np.maximum(hot - best_sup, 0.0)
                            lift_w = max(water - best_sup, 1.0)
                            cur_want = float(np.max(best_coil / (self.COIL_WK * lift_w))) if np.any(best_coil > 0.0) else 0.0
                            bar_cap = max(self.ZERO_OA_MAX_BAR + 1.5, cur_want * cur_want)
                            water_cap_safe = self.COIL_WK * math.sqrt(min(bar_cap, 16.0)) * max(water - best_sup, 0.0)
                            need_target = (low_pulse - temp) / gain + tie * low_pulse - pull
                            coil_target = np.clip(
                                need_target + best_cond * (low_pulse - best_sup),
                                best_coil,
                                np.minimum(discharge_cap, water_cap_safe),
                            )
                            p_after = (temp + gain * (coil_target + best_cond * best_sup + pull)) / (
                                1.0 + gain * (best_cond + tie)
                            )
                            overheat = float(np.max(np.maximum(p_after[active_group] - c_hi_real, 0.0))) if np.any(active_group) else 0.0
                            added = cand_p & (coil_target > best_coil + 25.0)
                            if overheat <= 0.02 and np.any(added):
                                best_coil = np.where(added, coil_target, best_coil)
                                if self._pump_eff_low is not None and self._pump_eff_w is not None:
                                    self._pump_eff_low[group] = np.where(added, low_pulse, low)
                                    self._pump_eff_w[group] = np.where(added, w_pulse, w_comfort_group)
                                self.stats["v6_duty_pulse_steps"] += 1
                        else:
                            need_low_pulse = (low_pulse - temp) / gain + tie * low_pulse - pull
                            p_res = self._search_mode(
                                temp, low_pulse, high, gain, tie, pull,
                                need_low_pulse, need_high, back, outside, water, max_flow,
                                elec_weight, w_pulse, active_group, mode=1,
                            )
                            (
                                _pcost, p_p, p_s, p_r,
                                p_full, p_cond, p_sup, p_coil, _pmiss, p_chill, p_after,
                            ) = p_res

                            overheat = (
                                float(np.max(np.maximum(p_after[active_group] - c_hi_real, 0.0)))
                                if np.any(active_group)
                                else 0.0
                            )
                            orig_under = (
                                float(np.max(np.maximum(c_lo_real - best_after[active_group], 0.0)))
                                if np.any(active_group)
                                else 0.0
                            )
                            pulse_under = (
                                float(np.max(np.maximum(c_lo_real - p_after[active_group], 0.0)))
                                if np.any(active_group)
                                else 0.0
                            )
                            if (
                                overheat <= 0.02
                                and pulse_under <= orig_under + 0.01
                                and p_p <= self.pulse_max_p
                                and float(np.sum(p_coil)) > float(np.sum(best_coil)) + 25.0
                            ):
                                best_p, best_s, best_r = p_p, p_s, p_r
                                best_full, best_cond, best_sup = p_full, p_cond, p_sup
                                best_coil, best_chill, best_after = p_coil, p_chill, p_after
                                best_miss = float(np.sum(
                                    np.maximum(low - p_after, 0.0) + np.maximum(p_after - high, 0.0)
                                ))
                                if self._pump_eff_low is not None and self._pump_eff_w is not None:
                                    self._pump_eff_low[group] = low_pulse
                                    self._pump_eff_w[group] = w_pulse
                                self.stats["v6_duty_pulse_steps"] += 1
        else:
            # Exact V4 Zero-OA-Tax Floor Micro Co-Heating when `enable_duty_cycle=False`
            taper = float(np.clip((rem - 0.15) / max(self.ZERO_OA_TAPER_HOURS, 1e-6), 0.0, 1.0))
            if (
                now
                and chosen_mode == 1
                and best_chill <= 1.0
                and taper > 0.05
                and (back - outside) >= self.ZERO_OA_MIN_DELTA_K
                and water > best_sup + 2.0
            ):
                charge_h = self.ZERO_OA_MICRO_K * taper
                target_h = np.minimum(high - 0.50, low + charge_h)
                cooling_drift = floating < (temp - 0.005)
                occ_ok = (self.occ_est[group] >= 0.18) if self.enable_occ_gating else True
                cand = active_group & occ_ok & cooling_drift & (floating < target_h)
                if np.any(cand):
                    hot = min(self.DISCHARGE_LIMIT, water)
                    discharge_cap = best_cond * np.maximum(hot - best_sup, 0.0)
                    lift_w = max(water - best_sup, 1.0)
                    cur_want = float(np.max(best_coil / (self.COIL_WK * lift_w))) if np.any(best_coil > 0.0) else 0.0
                    bar_cap = max(self.ZERO_OA_MAX_BAR, cur_want * cur_want)
                    water_cap_safe = self.COIL_WK * math.sqrt(min(bar_cap, 16.0)) * max(water - best_sup, 0.0)
                    need_target = (target_h - temp) / gain + tie * target_h - pull
                    coil_target = np.clip(
                        need_target + best_cond * (target_h - best_sup),
                        best_coil,
                        np.minimum(discharge_cap, water_cap_safe),
                    )
                    added = cand & (coil_target > best_coil + 25.0)
                    if np.any(added):
                        best_coil = np.where(added, coil_target, best_coil)
                        self.stats["zero_oa_coheat_ahu_steps"] += 1

        return {
            "run": 1,
            "pressure": best_p,
            "setpoint": best_s,
            "recirc": best_r,
            "damper": np.clip(best_cond / np.maximum(best_full, 1e-9), self.DAMPER_FLOOR, 1.0),
            "conductance": best_cond,
            "supply": np.full(group.size, best_sup),
            "coil": best_coil,
            "miss": best_miss,
            "chiller_w": best_chill,
        }

    def _decide(self, obs):
        if not (
            self.enable_duty_cycle
            or self.enable_per_ahu_jit
            or self.enable_eod_coast
            or self.enable_tou_precool
        ):
            return super()._decide(obs)

        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        outside_mean = float(np.mean(outside)) if outside.size > 0 else 290.0
        if self.ambient_ewma is None:
            self.ambient_ewma = outside_mean
            self.daily_tout_max_ewma = outside_mean
        else:
            self.ambient_ewma = 0.9965 * self.ambient_ewma + 0.0035 * outside_mean
        if outside_mean > self.today_tout_max:
            self.today_tout_max = outside_mean

        z_outside = self._zone_outside_array(outside)
        count = self._occupant_count(obs)
        self._observe(reading, z_outside, count)

        hour, day = self._clock(obs)
        try:
            self._sense(obs, hour)
        except Exception:
            self.sense_dead = True
            self.released[:] = False
            self.single_zone_released[:] = False

        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)
        soon_flag = bool(obs[self.soon_col] > 0.5) if self.soon_col is not None else None

        estimate = reading
        if self.applied:
            estimate = self._step_model(reading, self.applied[-1], self._mode_load(self.applied[-1][3]))
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)
        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)

        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        elec_weight, comfort_base_per_ahu = self._reward_rates(hour, day)
        low, high, now, engaged, c_lo_real, c_hi_real = self._targets(
            obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count,
        )
        self._update_precool_state(estimate, c_lo_real, c_hi_real, outside_mean, hour, day, now, engaged, elec_weight)
        w_comfort = self._zone_comfort_weights(hour, day, now, count, comfort_base_per_ahu, outside_mean, c_hi_real)

        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())

        if self.enable_duty_cycle:
            self._pump_eff_low = low.copy()
            self._pump_eff_w = w_comfort.copy()
        else:
            self._pump_eff_low = None
            self._pump_eff_w = None

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        total_chiller_w = 0.0

        for a, group in enumerate(self.members):
            if not group.size:
                continue
            ahu_eng = bool(self.ahu_engaged[a]) if self.enable_per_ahu_jit else engaged
            plan = self._dispatch(
                group,
                estimate[group],
                low[group],
                high[group],
                load[group],
                mass_now[group],
                float(outside[a]),
                water,
                max_flow[group],
                ahu_eng,
                elec_weight,
                w_comfort[group],
                hour,
                day,
                now,
                soon_flag,
                c_lo_real,
                c_hi_real,
                count,
            )
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            total_chiller_w += plan["chiller_w"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], self.sat_min, self.sat_max)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, self.pst_max)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        active_heat = coil > self.COIL_DEADBAND_W
        lift = np.maximum(water - supply, 1.0)
        want = np.where(active_heat, coil / (self.COIL_WK * lift), 0.0)
        pump_low = self._pump_eff_low if self._pump_eff_low is not None else low
        pump_w = self._pump_eff_w if self._pump_eff_w is not None else w_comfort
        self._pump_eff_low = None
        self._pump_eff_w = None

        if np.any(active_heat):
            pressure = self._optimize_shared_pump_pressure(
                want, active_heat, water, supply, conductance,
                estimate, pump_low, high, load, mass_now, z_outside, outside_mean, elec_weight, pump_w,
            )
        else:
            pressure = 0.0

        if pressure > 0.0:
            valve = np.clip(want / math.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * math.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)

        if now:
            self.recent_cool_ewma = 0.992 * self.recent_cool_ewma + 0.008 * (total_chiller_w * self.COOLING_COP)
            self.recent_heat_ewma = 0.992 * self.recent_heat_ewma + 0.008 * float(np.sum(delivered))

        if self.water_slot:
            eff_end = self.day_end - self.STEP_HOURS
            hours_rem = max(0.0, eff_end - hour) if now else 0.0
            if self.heat_clock == 0:
                total_coil_kw = float(np.sum(delivered)) / 1000.0
                if self.enable_pump_boiler_u:
                    c_pad = 1.6 if outside_mean < 265.0 else 0.7
                    if self.enable_eod_coast:
                        h_safety = self.eod_harvest_safety_cold if outside_mean < 265.0 else self.eod_harvest_safety_mild
                        h_win = self.eod_harvest_win_cold if outside_mean < 265.0 else self.eod_harvest_win_mild
                    else:
                        h_safety = 1.40 if outside_mean < 265.0 else 1.18
                        h_win = 0.45 if outside_mean < 265.0 else 0.65
                    coast_req_water = float(np.max(np.where(
                        active_heat,
                        supply + coil / (self.COIL_WK * math.sqrt(self.COAST_PUMP_BAR)) + c_pad,
                        self.wat_min,
                    )))
                    coast_req_water = float(np.clip(coast_req_water, 316.0 if outside_mean < 265.0 else 314.0, self.wat_max - 2.0))
                    stored_above_coast_kwh = self.TANK_KWH_PER_K * max(0.0, water - coast_req_water)
                    can_harvest_tank = (
                        now
                        and 0.0 < hours_rem <= h_win
                        and total_coil_kw > 0.1
                        and stored_above_coast_kwh >= h_safety * total_coil_kw * hours_rem
                    )
                else:
                    stored_kwh = self.TANK_KWH_PER_K * max(0.0, water - 316.0)
                    can_harvest_tank = (
                        now
                        and outside_mean > 266.0
                        and 0.0 < hours_rem <= 0.55
                        and stored_kwh >= 1.35 * total_coil_kw * hours_rem
                    )

                if can_harvest_tank:
                    self.stats["tank_harvest_steps"] += 1
                ref_bar = self.COAST_PUMP_BAR if can_harvest_tank else self.DESIGN_PUMP_BAR
                margin_k = 0.4 if can_harvest_tank else 1.0
                req_water = float(np.max(np.where(
                    active_heat,
                    supply + coil / (self.COIL_WK * math.sqrt(ref_bar)) + margin_k,
                    self.wat_min,
                )))
                min_floor = self.wat_min if can_harvest_tank else self.HOT_WATER_MIN
                req_water = float(np.clip(req_water, min_floor, self.wat_max))
                if can_harvest_tank:
                    self.water_target = self.wat_min
                elif req_water >= self.water_target:
                    self.water_target = req_water
                else:
                    self.water_target = 0.72 * self.water_target + 0.28 * req_water
            elif self.prewarm_water_target > self.wat_min:
                self.water_target = self.prewarm_water_target
            elif self.heat_clock < self.WATER_IDLE_STEPS and now:
                self.water_target = max(self.wat_min, 0.84 * self.water_target + 0.16 * self.wat_min)
            else:
                self.water_target = self.wat_min
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", self.water_target, self.wat_min, self.wat_max)

        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, self.dp_max)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now, z_outside))
        if len(self.applied) > 4:
            del self.applied[0]
        moving = conductance / self.AIR_WK
        if np.any(moving > 0.0):
            self.last_flow = np.where(moving > 0.0, moving, 1e-3)
        self.k += 1
        return {
            "continuous_action": np.clip(np.nan_to_num(continuous, nan=-1.0), -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }
