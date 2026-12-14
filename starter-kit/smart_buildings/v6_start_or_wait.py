"""Compare immediate and one-step-delayed warm-up near the original V6 start."""

import numpy as np

from v6_residual_mlp import CORRECTION_BLEND, MAX_CORRECTION_K, predict, warmup_features


def preview_warmup(self, estimate, mass, outside, max_flow, water, target, wait, elec_weight, comfort_weight, *, delay_steps=1):
    # A heating-only approximation for comparison. Both alternatives
    # have identical weather, plant limits, arrival, and horizon.
    temps = np.stack((estimate, estimate))
    masses = np.stack((mass, mass))
    tie = self.coupling + self.ua
    power = np.zeros(2)
    score = np.zeros(2)
    occupied_shortfall = np.zeros(2)
    steps_to_arrival = max(1, int(round(wait / self.STEP_HOURS)))
    gain = self.gain
    pressures = np.array([self.PRESSURE_FLOOR, 420.0, 750.0, min(self.pst_max, 1350.0)])
    pressures = np.unique(np.clip(pressures, self.PRESSURE_FLOOR, self.pst_max))
    pressure_factor = np.sqrt(pressures / self.DESIGN_PRESSURE)
    hot = min(self.DISCHARGE_LIMIT, water)
    for step in range(steps_to_arrival + 6):
        occupied = step >= steps_to_arrival
        occupancy_load = self._mode_load(occupied)
        pull = occupancy_load + masses * self.coupling + self.ua * outside
        passive = (temps + gain * pull) / (1.0 + gain * tie)
        if occupied:
            low = np.broadcast_to(target, temps.shape)
        else:
            gap = np.maximum(target - temps, 0.0)
            low = np.minimum(target, temps + gap / max(1.0, steps_to_arrival - step - 2.5))
        after = passive.copy()
        for group in self.members:
            if not group.size:
                continue
            # V6's 70% recirculation is its normal cold heating mode.
            t = temps[:, group]
            goal = low[:, group]
            mixed = self.RECIRCULATION_CAP * np.average(t, axis=1, weights=max_flow[group])
            mixed += (1.0 - self.RECIRCULATION_CAP) * outside[group[0]]
            supply = mixed[:, None, None]
            tie_g, gain_g = tie[group], gain[group]
            need = ((goal - t) / gain_g + tie_g * goal - pull[:, group])[:, None, :]
            full = self.AIR_WK * max_flow[group] * pressure_factor[:, None]
            flow = np.clip(need / np.maximum(hot - goal[:, None, :], 0.5), self.DAMPER_FLOOR * full, full)
            lift = np.maximum(water - supply, 1.0)
            coil = np.clip(
                need + flow * (goal[:, None, :] - supply), 0.0,
                np.minimum(flow * np.maximum(hot - supply, 0.0), self.COIL_WK * np.sqrt(self.dp_max) * lift),
            )
            t_after = (t[:, None, :] + gain_g * (coil + flow * supply + pull[:, None, group])) / (
                1.0 + gain_g * (flow + tie_g)
            )
            fan = flow.sum(axis=2) / self.AIR_WK * pressures / self.FAN_EFFICIENCY * (2.0 - self.RECIRCULATION_CAP)
            want = coil / (self.COIL_WK * lift)
            pump = self.PUMP_W_COEFF * np.max(want, axis=2) ** 2 * want.sum(axis=2)
            watts = coil.sum(axis=2) + elec_weight * (fan + pump)
            on_cost = watts + comfort_weight * np.maximum(goal[:, None, :] - t_after, 0.0).sum(axis=2)
            idx = np.argmin(on_cost, axis=1)
            rows = np.arange(2)
            off_cost = comfort_weight * np.maximum(goal - passive[:, group], 0.0).sum(axis=1)
            run = on_cost[rows, idx] < off_cost
            if step < delay_steps:
                run[1] = False
            power += np.where(run, watts[rows, idx], 0.0)
            after[:, group] = np.where(run[:, None], t_after[rows, idx], passive[:, group])
        if occupied:
            misses = np.maximum(target - after, 0.0)
            occupied_shortfall = np.maximum(occupied_shortfall, misses.max(axis=1))
            score += comfort_weight * misses.sum(axis=1)
        masses += self.MASS_RATE * (after - masses)
        temps = after
    return (power + score) * self.STEP_HOURS / 1000.0, occupied_shortfall

def make_start_or_wait(base_class, *, weights=None):
    class StartOrWait(base_class):
        def reset(self):
            super().reset()
            self.start_decisions = []
            self.resume_step = -1
            self.resume_wait_hours = 0.0

        def _compute_jit_lead_hours(self, *args):
            return max(super()._compute_jit_lead_hours(*args), self.resume_wait_hours)

        def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
            wait = self._hours_to_start(hour, day) + max(0.0, self.expected_arrival_hour - self.day_start)
            resume = self.k == self.resume_step
            self.resume_wait_hours = wait if resume and 0.0 < wait <= self.LEAD_MAX_HOURS else 0.0
            previously_started = self.precond_ran_today
            result = super()._targets(obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count)
            self.resume_wait_hours = 0.0
            low, high, now, engaged, real_low, real_high = result
            if (
                resume or previously_started or now or not engaged or not self.applied
                or wait <= 2 * self.STEP_HOURS or wait > self.LEAD_MAX_HOURS
                or float(np.mean(z_outside)) > 273.15
                or float(np.max(estimate)) > real_high + 0.05
                or (count is not None and count > 0.0)
            ):
                return result
            state = estimate
            if weights is not None:
                features = warmup_features(self, obs, estimate, mass_now, z_outside, water, count, wait)
                correction = CORRECTION_BLEND * predict(features, weights)
                state = estimate + np.clip(correction, -MAX_CORRECTION_K, MAX_CORRECTION_K)
            margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
            elec_weight, comfort_base = self._reward_rates(self.day_start, day)
            comfort_weight = float(np.clip(comfort_base * self.na / self.nz, 13500.0, 34500.0))
            cost, miss = preview_warmup(
                self, state, mass_now, z_outside, max_flow, water, real_low + margin, wait,
                elec_weight, comfort_weight,
            )
            defer = bool(cost[1] < cost[0] and miss[1] <= miss[0] + 0.05)
            self.start_decisions.append({
                "step": self.k, "time_hour": hour, "wait_hours": wait,
                "deferred": defer, "wait_minus_now_kwh_equivalent": float(cost[1] - cost[0]),
                "arrival_shortfall_delta_K": float(miss[1] - miss[0]),
            })
            if defer:
                self.resume_step = self.k + 1
                self.precond_ran_today = False
                return (
                    np.full(self.nz, real_low - self.SETBACK_COLD),
                    np.full(self.nz, real_high + self.SETBACK_WARM),
                    now, False, real_low, real_high,
                )
            return result

    return StartOrWait
