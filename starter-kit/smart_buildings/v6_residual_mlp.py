"""Causal one-step residual features and warm-up-only inference for V6."""

import numpy as np


FEATURE_NAMES = (
    "temp_above_heating_bound", "predicted_temp_change", "outside_minus_room",
    "mass_minus_room", "air_conductance_per_area", "supply_minus_room",
    "reheat_per_area", "gain_ratio", "envelope_ua_per_area", "load_per_area",
    "innovation_noise", "building_occupancy_density", "hours_to_arrival", "water_above_310",
)
MAX_CORRECTION_K = 0.35
CORRECTION_BLEND = 0.70


def predict(features, weights):
    x = np.clip((features - weights["x_mean"]) / weights["x_std"], -5.0, 5.0)
    h1 = np.tanh(x @ weights["W1"] + weights["b1"])
    h2 = np.tanh(h1 @ weights["W2"] + weights["b2"])
    return (h2 @ weights["W3"] + weights["b3"]).ravel() * weights["y_std"] + weights["y_mean"]


def warmup_features(policy, obs, estimate, mass_now, z_outside, water, count, wait):
    reading = policy._zone_temperatures(obs)
    record = policy.applied[-1]
    area = np.maximum(policy.area, 1.0)
    return np.column_stack((
        reading - policy.comfort[0], estimate - reading, z_outside - reading,
        mass_now - reading, record[0] / area, record[1] - reading,
        record[2] / area, policy.gain / policy.gain0, policy.ua / area,
        policy.load / area, policy.noise, np.full(policy.nz, (count or 0.0) / policy.nz),
        np.full(policy.nz, wait), np.full(policy.nz, water - 310.0),
    ))


def make_residual_policy(base_class, *, weights=None):
    class ResidualV6(base_class):
        def reset(self):
            super().reset()
            self.residual_features = None
            self.pending_forecast = None
            self.samples_x = []
            self.samples_y = []
            self.mlp_steps = 0
            self.changed_leads = 0
            self.lead_delta_minutes = 0.0

        def get_action(self, obs):
            if weights is None and self.pending_forecast is not None:
                features, forecast = self.pending_forecast
                residual = self._zone_temperatures(obs) - forecast
                valid = np.isfinite(residual) & np.all(np.isfinite(features), axis=1)
                self.samples_x.append(features[valid].astype(np.float32))
                self.samples_y.append(residual[valid].astype(np.float32))
            self.pending_forecast = None
            self.residual_features = None
            return super().get_action(obs)

        def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
            wait = self._hours_to_start(hour, day) + max(0.0, self.expected_arrival_hour - self.day_start)
            outside_limit = 278.15 if weights is None else 273.15
            if self.applied and 0.0 < wait <= self.LEAD_MAX_HOURS + 0.5 and float(np.mean(z_outside)) <= outside_limit:
                self.residual_features = warmup_features(
                    self, obs, estimate, mass_now, z_outside, water, count, wait,
                )
            return super()._targets(obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count)

        def _compute_jit_lead_hours(self, estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow):
            args = (comfort_low, comfort_high, mass_now, z_outside, max_flow)
            lead = super()._compute_jit_lead_hours(estimate, *args)
            features = self.residual_features
            if features is None or np.max(comfort_low - estimate) <= 0.05 or np.max(estimate - comfort_high) > 0.05:
                return lead
            if weights is None:
                # The next observation will contain the temperature reached
                # under the previous command, which V6 has just forecast.
                self.pending_forecast = features, estimate.copy()
                return lead
            correction = CORRECTION_BLEND * predict(features, weights)
            corrected = estimate + np.clip(correction, -MAX_CORRECTION_K, MAX_CORRECTION_K)
            adjusted = super()._compute_jit_lead_hours(corrected, *args)
            self.mlp_steps += 1
            self.changed_leads += int(abs(adjusted - lead) > 1e-6)
            self.lead_delta_minutes += 60.0 * (adjusted - lead)
            return adjusted

    return ResidualV6
