"""V3 dispatch with candidate-specific return air and a shared AHU flow cap."""

import math

import numpy as np

from my_policy import OptimizedHeatBalancePolicy


class AirflowAwarePolicy(OptimizedHeatBalancePolicy):
    name = "airflow_aware_dispatch"

    # Starter Kit scenario generator default: ten VAVs at 2 m³/s each.
    # Both building_train_8 scenarios used for this experiment use this size.
    AHU_MAX_FLOW_M3_S = 20.0

    def _requested_conductance(self, supply, temp, lo, hi, nl, nh, full, least, water, hot):
        heat = least * (supply - lo) < nl
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        useful = np.maximum(least, water_cap / np.maximum(hot - supply, 0.5))
        g_heat = np.clip(nl / np.maximum(hot - lo, 0.5), least, np.minimum(full, useful))
        g_warm = np.clip(nl / np.maximum(supply - lo, 0.5), least, full)
        g_heat = np.where(supply > lo + 0.5, g_warm, g_heat)
        cool = least * (supply - hi) > nh
        g_cool = np.where(
            supply < hi - 0.3,
            np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
            np.where(supply < temp, full, least),
        )
        return np.where(heat, g_heat, np.where(cool, g_cool, least))

    def _eval_grid(
        self, p, s, r, temp, low, high, gain, tie, pull, need_low, need_high,
        back, outside, water, max_flow,
    ):
        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]
        supply = np.minimum(s, r * back + (1.0 - r) * outside)[:, None]

        # Seed the dampers from the previous step, then refine them using the
        # return temperature those candidate dampers would produce.
        for _ in range(2):
            requested = self._requested_conductance(
                supply, temp[None, :], lo, hi, nl, nh, full, least, water, hot,
            )
            total = requested.sum(axis=1)
            return_air = np.divide(
                requested @ temp, total, out=np.full_like(total, back), where=total > 0.0,
            )
            mixed = r * return_air + (1.0 - r) * outside
            supply = np.minimum(s, mixed)[:, None]

        # The simulator applies the same multiplier to every VAV on an AHU.
        # This preserves the relative return-air weights computed above.
        flow_cap = self.AHU_MAX_FLOW_M3_S * self.AIR_WK
        ratio = np.minimum(1.0, flow_cap / np.maximum(total, 1e-9))
        conductance = requested * ratio[:, None]
        air = conductance.sum(axis=1)
        water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
        coil = np.clip(
            nl + conductance * (lo - supply),
            0.0,
            np.minimum(conductance * np.maximum(hot - supply, 0.0), water_cap),
        )

        after = (temp + gain * (coil + conductance * supply + pull)) / (
            1.0 + gain * (conductance + tie)
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP
        want_c = coil / (self.COIL_WK * np.maximum(water - supply, 1.0))
        p_req = np.clip(np.max(want_c, axis=1) ** 2, 0.0, 20.0)
        pump = self.PUMP_W_COEFF * p_req * np.sum(want_c, axis=1)
        cost = (
            self.ELECTRIC_WEIGHT * (fan + chiller + pump)
            + coil.sum(axis=1)
            + self.COMFORT_W_PER_K * miss.sum(axis=1)
        )
        best = int(np.argmin(cost))
        if np.any(total > flow_cap + self.AIR_WK * 1e-9):
            self.stats["flow_cap_grid_calls"] = self.stats.get("flow_cap_grid_calls", 0) + 1
        # V3 recovers the command as conductance / full. Scale both terms
        # together so the issued damper stays at requested / unrestricted full.
        return (
            best,
            float(cost[best]),
            full[best] * ratio[best],
            conductance[best],
            float(supply[best, 0]),
            coil[best],
            float(miss[best].sum()),
        )
