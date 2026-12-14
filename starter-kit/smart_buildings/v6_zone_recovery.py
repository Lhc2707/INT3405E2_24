"""Zone-wise heating recovery and staged morning warm-up for V6."""

import numpy as np


def make_recovery_policy(base_class, *, learn_rate=False, stage_zones=False):
    class ZoneRecoveryV6(base_class):
        def reset(self):
            super().reset()
            self.recovery_rate_ratio = np.ones(self.nz)
            self.recovery_samples = np.zeros(self.nz, dtype=int)
            self.warmup_zone_steps = None
            self.recovery_stats = {"rate_used_steps": 0, "deferred_zone_steps": 0}

        def _observe(self, reading, z_outside_now, count_now):
            if learn_rate and self.seen is not None and len(self.applied) >= 2:
                record = self.applied[-2]
                if not record[3] and float(np.mean(record[5])) <= 273.15:
                    load = self._mode_load(record[3])
                    heating = self._step_model(self.seen, record, load)
                    zero = np.zeros(self.nz)
                    passive_record = (zero, record[1], zero, *record[3:])
                    passive = self._step_model(self.seen, passive_record, load)
                    expected_response = heating - passive
                    observed_response = reading - passive
                    valid = (expected_response >= 0.15) & np.isfinite(observed_response)
                    ratio = np.clip(observed_response / np.maximum(expected_response, 0.15), 0.60, 1.50)
                    self.recovery_rate_ratio[valid] += 0.08 * (
                        ratio[valid] - self.recovery_rate_ratio[valid]
                    )
                    self.recovery_samples[valid] += 1
            super()._observe(reading, z_outside_now, count_now)

        def _compute_jit_lead_hours(self, estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow):
            self.warmup_zone_steps = None
            cold_gap = np.maximum(0.0, comfort_low - estimate)
            hot_gap = float(np.max(estimate - comfort_high))
            if float(np.mean(z_outside)) > 273.15 or hot_gap > 0.05 or cold_gap.max() <= 0.05:
                return super()._compute_jit_lead_hours(
                    estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow,
                )

            # Start from V6's heat-balance recovery rate, then correct it
            # with each zone's observed response to delivered warm air.
            airflow = 0.55 * self.AIR_WK * max_flow
            midpoint = 0.5 * (estimate + comfort_low)
            exterior = self.ua if self.enable_pump_boiler_u else np.zeros(self.nz)
            tie = self.coupling + exterior
            heat = np.maximum(
                260.0,
                airflow * np.maximum(306.5 - midpoint, 4.0) + self.load
                + exterior * (z_outside - midpoint) + self.coupling * (mass_now - midpoint),
            )
            rate = self.gain * heat / (1.0 + self.gain * (airflow + tie))
            if learn_rate:
                confidence = np.minimum(self.recovery_samples / 12.0, 1.0)
                rate *= 1.0 + confidence * (self.recovery_rate_ratio - 1.0)
                if np.any(confidence > 0.0):
                    self.recovery_stats["rate_used_steps"] += 1
            self.warmup_zone_steps = self.lead_scale * np.where(
                cold_gap > 0.05, 3.2 + 1.55 * cold_gap / np.maximum(rate, 0.22), 0.0,
            )
            return float(np.clip(self.warmup_zone_steps.max() / 12.0, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))

        def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
            low, high, now, engaged, real_low, real_high = super()._targets(
                obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count,
            )
            if stage_zones and not now and engaged and self.warmup_zone_steps is not None:
                wait = self._hours_to_start(hour, day) + max(0.0, self.expected_arrival_hour - self.day_start)
                # Keep a three-step reserve. The staged target allows only
                # 0.1 K of passive drift, so fast rooms cannot coast far away.
                defer = (self.warmup_zone_steps < wait * 12.0 - 3.0) & (estimate < low)
                low = np.where(defer, np.maximum(real_low - self.SETBACK_COLD, estimate - 0.1), low)
                self.recovery_stats["deferred_zone_steps"] += int(defer.sum())
            return low, high, now, engaged, real_low, real_high

    return ZoneRecoveryV6
