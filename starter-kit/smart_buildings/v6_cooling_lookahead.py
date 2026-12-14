"""Rerank V6 cooling commands with a four-step thermal forecast."""

import numpy as np


FORECAST_STEPS = 4


def make_cooling_lookahead_policy(base_class):
    class CoolingLookaheadV6(base_class):
        def reset(self):
            super().reset()
            self.cooling_context = None
            self.cooling_checked = 0
            self.cooling_changed = 0
            self.cooling_buffer_selected = 0

        def _dispatch(
            self, group, temp, low, high, load, mass, outside, water, max_flow,
            engaged, elec_weight, w_comfort_group, hour, day, now, soon,
            c_lo_real, c_hi_real, count,
        ):
            self.cooling_context = (mass, self.coupling[group]) if now and self.precool_target_shift <= 0.05 else None
            try:
                return super()._dispatch(
                    group, temp, low, high, load, mass, outside, water, max_flow,
                    engaged, elec_weight, w_comfort_group, hour, day, now, soon,
                    c_lo_real, c_hi_real, count,
                )
            finally:
                self.cooling_context = None

        def _search_mode(
            self, temp, low, high, gain, tie, pull, need_low, need_high, back,
            outside, water, max_flow, elec_weight, w_comfort_group, active_group, mode=0,
        ):
            original = super()._search_mode(
                temp, low, high, gain, tie, pull, need_low, need_high, back,
                outside, water, max_flow, elec_weight, w_comfort_group, active_group, mode=mode,
            )
            if mode != -1 or self.cooling_context is None or original[9] <= 0.0:
                return original

            p0, s0, r0 = original[1:4]
            self.cooling_checked += 1
            candidates = np.array([
                (p0, s0, r0, 0.0),
                (p0 * 0.88, s0 - 0.8, r0, 0.0),
                (p0 * 1.12, s0 + 0.8, r0, 0.0),
                (p0, s0 - 0.5, r0, 0.0),
                (p0, s0 + 0.5, r0, 0.0),
                (p0, s0, r0 - 0.04, 0.0),
                (p0, s0, r0 + 0.04, 0.0),
                (p0, s0, r0, 0.20),
                (p0 * 1.12, s0 - 0.8, r0, 0.20),
            ]).T
            p, s, r, reserve = candidates
            p = np.clip(p, self.PRESSURE_FLOOR, self.pst_max)
            s = np.clip(s, self.sat_min, self.sat_max)
            r = np.clip(r, 0.0, self.RECIRCULATION_CAP)
            full = self.AIR_WK * max_flow * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
            minimum = self.DAMPER_FLOOR * full
            fan_rate = p / (self.AIR_WK * self.FAN_EFFICIENCY) * (2.0 - r)
            masses, coupling = self.cooling_context
            current = np.broadcast_to(temp, full.shape)
            predicted_mass = np.broadcast_to(masses, full.shape)
            return_air = np.full(len(p), back)
            cost = np.zeros(len(p))

            # Recompute each candidate's VAV flows every step. The candidate's
            # AHU settings and outdoor conditions are held over the forecast.
            for step in range(FORECAST_STEPS):
                driving = pull + coupling * (predicted_mass - masses)
                mixed = r * return_air + (1.0 - r) * outside
                supply = np.minimum(s, mixed)[:, None]
                target = high
                if step == 0:
                    target = np.maximum(low, high - reserve[:, None] * active_group)
                need = (target - current) / gain + tie * target - driving
                sized = np.clip(-need / np.maximum(target - supply, 0.08), minimum, full)
                conductance = np.where(
                    (supply < target - 0.08) & (minimum * (supply - target) > need),
                    sized, minimum,
                )
                after = (current + gain * (conductance * supply + driving)) / (1.0 + gain * (conductance + tie))
                miss = np.maximum(low - after, 0.0) + np.maximum(after - high, 0.0)
                miss_eff = np.where(miss <= 5.0, miss, 5.0 + 0.2 * (miss - 5.0) ** 2)
                air = conductance.sum(axis=1)
                chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
                step_cost = elec_weight * (air * fan_rate + chiller) + miss_eff @ w_comfort_group
                cost += step_cost
                if step == 0:
                    first = step_cost, conductance, supply, miss, chiller, after
                return_air = np.sum(conductance * after, axis=1) / np.maximum(air, 1e-9)
                predicted_mass = predicted_mass + self.MASS_RATE * (after - predicted_mass)
                current = after

            first_cost, conductance, supply, miss, chiller, after = first
            if not np.isclose(first_cost[0], original[0], rtol=1e-9, atol=1e-7):
                raise ValueError("Cooling forecast first step does not match the V6 plan")
            eligible = np.max(miss[:, active_group], axis=1) <= np.max(miss[0, active_group]) + 0.05
            best = int(np.argmin(np.where(eligible, cost, np.inf)))
            if best == 0 or cost[best] >= cost[0] - 1e-6:
                return original
            self.cooling_changed += 1
            self.cooling_buffer_selected += int(reserve[best] > 0)
            # The base controller still compares this first move with OFF.
            return (
                float(first_cost[best]), float(p[best]), float(s[best]), float(r[best]),
                full[best], conductance[best], float(supply[best, 0]), np.zeros_like(temp),
                float(miss[best].sum()), float(chiller[best]), after[best],
            )

    return CoolingLookaheadV6
