"""Advance V6 warm-up by at most two steps, optionally gated by forecast risk."""

import math

import numpy as np

from v6_start_or_wait import preview_warmup


EARLY_MINUTES = 10
RISK_SHORTFALL_K = 0.20
MIN_EXPECTED_GAIN_K = 0.05


def make_early_heat_policy(base_class, *, risk_only):
    class EarlyHeatV6(base_class):
        def reset(self):
            super().reset()
            self.early_heat_context = None
            self.early_heat_latched = False
            self.early_heat_decisions = []

        def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
            wait = self._hours_to_start(hour, day) + max(0.0, self.expected_arrival_hour - self.day_start)
            if wait > self.LEAD_MAX_HOURS + EARLY_MINUTES / 60.0 + 1e-4:
                self.early_heat_latched = False
            self.early_heat_context = wait, water, hour, day, count
            result = super()._targets(obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count)
            self.early_heat_context = None
            return result

        def _compute_jit_lead_hours(self, estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow):
            lead = super()._compute_jit_lead_hours(estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow)
            if self.early_heat_context is None:
                return lead
            wait, water, hour, day, count = self.early_heat_context
            gap = wait - lead
            if (
                lead <= 0.0 or gap <= 0.0 or wait <= self.STEP_HOURS
                or float(np.mean(z_outside)) > 273.15
                or float(np.max(comfort_low - estimate)) <= 0.05
                or float(np.max(estimate - comfort_high)) > 0.05
                or (count is not None and count > 0.0)
            ):
                return lead
            if self.early_heat_latched:
                return max(wait + 1e-6, lead)
            if gap > EARLY_MINUTES / 60.0 + 1e-4:
                return lead

            allow = True
            shortfall_now = None
            shortfall_later = None
            if risk_only:
                elec_weight, comfort_base = self._reward_rates(self.day_start, day)
                comfort_weight = float(np.clip(comfort_base * self.na / self.nz, 13500.0, 34500.0))
                wait_steps = max(1, min(2, math.ceil(gap / self.STEP_HOURS - 1e-3)))
                _, shortfalls = preview_warmup(
                    self, estimate, mass_now, z_outside, max_flow, water, comfort_low, wait,
                    elec_weight, comfort_weight, delay_steps=wait_steps,
                )
                shortfall_now, shortfall_later = map(float, shortfalls)
                allow = (
                    shortfall_later >= RISK_SHORTFALL_K
                    and shortfall_later - shortfall_now >= MIN_EXPECTED_GAIN_K
                )
            self.early_heat_decisions.append({
                "step": self.k, "hour": hour, "minutes_ahead_of_v6": 60.0 * gap,
                "advance": bool(allow), "shortfall_now_K": shortfall_now, "shortfall_later_K": shortfall_later,
            })
            if allow:
                self.early_heat_latched = True
                return wait + 1e-6
            return lead

    return EarlyHeatV6
