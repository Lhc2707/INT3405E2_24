"""Optional modifications to the V6 physical dispatch and thermal observer."""

import numpy as np


def make_v6_experiment(base_class, *, cold_jit=False, hot_arrival=False):
    class V6Experiment(base_class):
        def _compute_jit_lead_hours(self, estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow):
            lead = super()._compute_jit_lead_hours(
                estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow,
            )
            if cold_jit and lead > 0.0 and float(np.mean(z_outside)) <= 273.15:
                cold_gap = float(np.max(comfort_low - estimate))
                hot_gap = float(np.max(estimate - comfort_high))
                if cold_gap > max(1.0, hot_gap):
                    # Limit the reduction to three simulator steps. V6's
                    # feedback on arrival still adapts the base lead estimate.
                    shorter = max(self.LEAD_MIN_HOURS, lead - min(0.25, 0.15 * lead))
                    if shorter < lead:
                        self.stats["cold_jit_shortened_steps"] = self.stats.get("cold_jit_shortened_steps", 0) + 1
                    lead = shorter
            return lead

        def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
            low, high, now, engaged, real_low, real_high = super()._targets(
                obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count,
            )
            if not hot_arrival or not engaged or float(np.mean(z_outside)) < real_high:
                return low, high, now, engaged, real_low, real_high

            elapsed = (hour - self.day_start + 12.0) % 24.0 - 12.0
            arriving = (now and count is not None and count > 0.0 and -0.1 <= elapsed < 1.5)
            about_to_open = not now and 0.0 < self._hours_to_start(hour, day) <= 0.35
            if arriving or about_to_open:
                # Leave a SMALL cooldown margin only where temperatures are
                # already close to the cooling bound, and leave released VAVs alone.
                near_edge = (estimate > real_high - 0.5) & (high <= real_high + 0.5)
                buffer = 0.20 * (1.0 - max(elapsed, 0.0) / 1.5)
                target = np.maximum(low + 0.1, real_high - buffer)
                high = np.where(near_edge, np.minimum(high, target), high)
            return low, high, now, engaged, real_low, real_high

    return V6Experiment
