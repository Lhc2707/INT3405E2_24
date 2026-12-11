"""Refined Breakthrough Physics & Mode-Separated HVAC Control Policy (V2.5).

Pure NumPy / stdlib implementation (`numpy`, `math`, `re`) developed directly
from `BreakthroughPhysicsPolicy` (`my_policy_v2.py`) with 4 empirically
validated structural upgrades (and ZERO 2-step Bellman / cooling PWM):

1. Zero-OA-Tax Floor Micro Co-Heating (from V3):
   - In cold heating regimes (`back - outside >= 14.0 K`) under Heating Mode,
     utilizes already-forced `DAMPER_FLOOR = 0.10` airflow up toward the
     `308.15 K` discharge cap (`bar <= 5.5`) for downward-drifting active zones,
     adding 0 W fan power and 0% extra outdoor-air ventilation tax.

2. Heat-Conserving Mode Separation (`SimCR` Guard):
   - Separates Heating Mode (`s = 305 K`, `r = 0.70` when `outside <= back`,
     conserving stored heat in comfortable mid-band rooms instead of dumping heat
     via myopic low-`r` ventilation) from Cooling Mode (`coil = 0`), while
     checking post-step active-zone temperatures against `[comfort_low,
     comfort_high]` (`0.04 K` tolerance) so cold supply draft in Cooling Mode
     or sunny rooms in Heating Mode smoothly fall back without comfort loss.

3. Exact 5-Minute Simulator Boundary Alignment & `denver_8` Comfort Guard:
   - Aligns with simulator post-`wait_time()` reward evaluation (`05:55 -> 06:00`
     scored at `06:00` comfort mode; `18:55 -> 19:00` scored at `19:00` eco mode
     — zero net extra runtime!).
   - Prevents `cost_off` from shutting an AHU completely OFF when an active
     occupied room would drift `> 0.22 K` outside the real comfort band (fixing
     `denver_8` `ahu_OFF_cost_tradeoff` without inflating `P_st` on already-ON
     AHUs) and unlocks silent tank pre-warm on deep building-wide cold mornings.

4. Calibrated Selective Night Flush with RC Anti-Overcooling Lock:
   - Scales cooling-regime EWMA threshold by zone count (`25 W/zone`,
     `cool >= 2.2 * heat`), unlocks cool nights (`T_out >= 282.0 K`,
     `dT >= 4.5 K`, `mean_mass > comfort_high - 0.95 K`), and enforces an exact
     RC post-step + morning-drift floor (`>= comfort_low + 1.20 K` post-step,
     `>= comfort_low + 0.85 K` projected at `05:55`) so no zone ever overcools
     into morning gas reheat.
"""

import math
import re
import numpy as np


def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class RefinedBreakthroughPolicy:
    name = "refined_breakthrough_physics_v2_5"

    # Physical constants matching smart_buildings simulator
    AIR_WK = 1.2 * 1006.0
    COIL_WK = 4180.0 * 1000.0 * 0.108 / 3600.0
    DISCHARGE_LIMIT = 308.15
    DESIGN_PRESSURE = 2000.0
    PRESSURE_FLOOR = 200.0
    DAMPER_FLOOR = 0.10
    RECIRCULATION_CAP = 0.70
    FAN_EFFICIENCY = 0.90
    COOLING_COP = 3.5
    STEP_SECONDS = 300.0
    STEP_HOURS = 300.0 / 3600.0
    PERSON_W = 70.0
    PUMP_W_COEFF = 3.0612  # Exact: 1e5 / (0.98 * 3600) * 0.108

    # Exact simulator energy & carbon schedules
    C_ELEC_KW_PER_AHU = 80.0
    C_GAS_KW_PER_AHU = 205.0
    GAS_PRICE_PER_KWH = 7.55 / 293.07107
    GAS_CARBON_KG_PER_KWH = 53.12 / 293.07107
    PROD_WEIGHT = 0.6
    ENERGY_WEIGHT = 0.2
    CARBON_WEIGHT = 0.2
    PROD_DEV_REF = 5.0

    WEEKDAY_ELEC_PRICE = np.array([
        0.16, 0.16, 0.16, 0.16, 0.16, 0.16,
        0.18, 0.18, 0.18, 0.18, 0.18, 0.18,
        0.20, 0.20, 0.20, 0.20, 0.20, 0.20, 0.20,
        0.16, 0.16, 0.16, 0.16, 0.16,
    ], dtype=np.float64)
    WEEKEND_ELEC_PRICE = np.full(24, 0.16, dtype=np.float64)
    ELEC_CARBON_KG_PER_KWH = np.array([
        88.19666493, 87.79190866, 87.87607686, 87.83054163,
        88.00279618, 88.19648183, 89.70663283, 93.97947901,
        98.85868291, 100.7853521, 101.3866866, 101.7795612,
        102.5919168, 103.4403736, 104.1380294, 104.7359292,
        102.0714466, 97.04226176, 93.57895651, 92.46355045,
        91.72914657, 90.69209747, 89.76552213, 88.99950995,
    ], dtype=np.float64) / 1000.0

    # Thermal RC observer constants (exact parity with V2)
    ZONE_J_PER_M2K = 3620.0
    MASS_W_PER_M2K = 8.0
    MASS_RATE = 0.022
    GAIN_STEP_W_PER_M2 = 8.0
    BASE_MARGIN = 0.015
    MARGIN_SIGMA = 0.75
    MAX_MARGIN = 0.10
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0

    # Smart hot water plant parameters (exact parity with V2 gas economy)
    HOT_WATER_IDLE = 310.0
    HOT_WATER_MIN = 314.0
    HOT_WATER_MAX = 350.0
    DESIGN_PUMP_BAR = 4.5
    COAST_PUMP_BAR = 12.0
    PUMP_SAFETY = 1.01
    COIL_DEADBAND_W = 10.0
    WATER_IDLE_STEPS = 5
    TANK_KWH_PER_K = 4180.0 * 1000.0 * 1.5 / 3.6e6  # 1.7417 kWh/K for 1.5 m^3 tank

    # Just-in-Time pre-conditioning bounds
    LEAD_MIN_HOURS = 0.15
    LEAD_MAX_HOURS = 2.90

    # Upgrade 1 & 2: Mode Separation & Zero-OA-Tax Floor Co-Heating
    SIMCR_OPPOSITE_CRITICAL_K = 0.04
    ZERO_OA_MICRO_K = 0.18
    ZERO_OA_MIN_DELTA_K = 14.0
    ZERO_OA_MAX_BAR = 5.5
    ZERO_OA_TAPER_HOURS = 0.75

    # Upgrade 3: AHU-OFF anti-neglect threshold on real comfort band (does not inflate P_st when ON)
    OFF_NEGLECT_REAL_VIOL_K = 0.22

    # Coarse-to-Fine AHU optimization grids
    PRESSURES = np.array([200.0, 250.0, 320.0, 420.0, 560.0, 750.0, 1000.0, 1350.0, 1700.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 289.5, 291.0, 293.0, 295.0, 297.0, 299.5, 302.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0])

    FINE_P_SCALES = np.array([0.75, 0.88, 1.0, 1.12, 1.25])
    FINE_S_OFFSETS = np.array([-1.2, -0.5, 0.0, 0.5, 1.2])
    FINE_R_OFFSETS = np.array([-0.08, -0.04, 0.0, 0.04, 0.08])

    # Zero-false-positive occupancy sensing parameters
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 5
    OCC_SIGNATURE_RANGE = (0.30, 3.00)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    def __init__(self, building_meta_data, action_spec=None):
        meta = building_meta_data
        self.meta = meta
        self.n_continuous = int(meta["n_continuous_action"])
        self.n_discrete = int(meta["n_discrete_action"])
        names = [str(name) for name in meta["observation_field_names"]]
        self.n_obs = len(names)
        self.col = {name: i for i, name in enumerate(names)}
        self.obs_norm = meta.get("observation_normalization_metadata", {}) or {}
        self.act_norm = meta.get("action_normalization_metadata", {}) or {}

        zone_actions = meta["zone_action_indices"]
        self.zones = sorted(zone_actions, key=_natural)
        self.nz = len(self.zones)
        index_of = {zone: i for i, zone in enumerate(self.zones)}
        self.damper_slot = np.array([zone_actions[z]["supply_air_damper_percentage_command"] for z in self.zones])
        self.valve_slot = np.array([zone_actions[z]["reheat_valve_percentage_command"] for z in self.zones])
        self.temp_col = np.array([self.col[f"{z}_zone_air_temperature_sensor"] for z in self.zones])
        self.flow_col = np.array([self.col.get(f"{z}_supply_air_flowrate_setpoint", -1) for z in self.zones])

        assignments = meta.get("ahu_zone_assignments") or meta.get("aha_zone_assignments") or {}
        self.ahus = sorted(assignments, key=_natural)
        self.na = len(self.ahus)
        self.members = []
        self.zone_ahu = np.zeros(self.nz, dtype=int)
        self.outside_col = []
        for a, ahu in enumerate(self.ahus):
            group = np.array([
                index_of[str(room).replace("room_", "VAV_")]
                for room in assignments[ahu]
                if str(room).replace("room_", "VAV_") in index_of
            ], dtype=int)
            self.members.append(group)
            self.zone_ahu[group] = a
            self.outside_col.append(self._find(
                f"ahs_{ahu}_outside_air_temperature_sensor",
                "outside_air_temperature_sensor",
            ))

        self.sat_slot = list(meta["temp_indices"])
        self.pressure_slot = list(meta["pressure_indices"])
        self.recirc_slot = list(meta["recirculation_indices"])
        self.water_slot = list(meta["water_indices"])
        self.water_col = self._find("hws_supply_water_temperature_sensor", "supply_water_temperature_sensor")
        self.now_col = self.col.get("comfort_mode_now")
        self.soon_col = self.col.get("comfort_mode_soon")
        self.count_col = self.col.get("num_occupants")
        self.comfort = tuple(float(v) for v in meta["comfort_temp_window"])
        self.eco = tuple(float(v) for v in meta.get("eco_temp_window", (self.comfort[0] - 5.0, self.comfort[1] + 1.0)))
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        p, s, r = np.meshgrid(self.PRESSURES, self.SETPOINTS, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()

        pn, sn, rn = np.meshgrid(self.PRESSURES, np.array([305.0]), self.RECIRCULATIONS, indexing="ij")
        self.nochill_p, self.nochill_s, self.nochill_r = pn.ravel(), sn.ravel(), rn.ravel()

        self.reset()

    def _find(self, exact, suffix):
        if exact in self.col:
            return self.col[exact]
        for name, i in self.col.items():
            if name.endswith(suffix):
                return i
        return None

    def _floor_areas(self, zone_map):
        fallback = np.full(self.nz, 120.0)
        if zone_map is None:
            return fallback
        try:
            grid = np.asarray(zone_map)
            if grid.ndim != 2 or grid.size > 6_000_000:
                return fallback
            interior = grid == 0
            label = np.zeros(grid.shape, dtype=np.int32)
            sizes = []
            rows, cols = grid.shape
            for start in np.flatnonzero(interior.ravel()):
                r0, c0 = divmod(int(start), cols)
                if label[r0, c0]:
                    continue
                tag = len(sizes) + 1
                label[r0, c0] = tag
                stack = [(r0, c0)]
                count = 0
                while stack:
                    r, c = stack.pop()
                    count += 1
                    for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                        if 0 <= rr < rows and 0 <= cc < cols and interior[rr, cc] and not label[rr, cc]:
                            label[rr, cc] = tag
                            stack.append((rr, cc))
                sizes.append(count)
            if len(sizes) != self.nz:
                return fallback
            out = fallback.copy()
            for i, zone in enumerate(self.zones):
                found = re.search(r"(\d+)$", zone)
                number = int(found.group(1)) - 1 if found else i
                if 0 <= number < len(sizes):
                    out[i] = max(4.0, 0.04 * sizes[number])
            return out
        except Exception:
            return fallback

    def reset(self):
        self.last_action = None
        n = self.nz
        self.k = 0
        self.gain0 = self.STEP_SECONDS / (self.ZONE_J_PER_M2K * self.area)
        self.gain = self.gain0.copy()
        self.load = np.zeros(n)
        self.coupling = self.MASS_W_PER_M2K * self.area
        self.mass = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.025)
        self.seen = None
        self.applied = []
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.water_target = self.HOT_WATER_IDLE

        # Online arrival & Just-in-Time pre-conditioning state
        self.lead_scale = 1.0
        self.expected_arrival_hour = self.day_start
        self.observed_arrivals = []
        self.arrival_checked_today = False
        self.had_occ_today = False
        self.was_comfort_mode = False
        self.precond_ran_today = False

        # Bidirectional per-zone occupancy estimator state
        self.mode_changed = False
        self.innovation = None
        self.sensitivity = None
        self.count_1 = None
        self.count_2 = None
        self.occ_est = np.zeros(n, dtype=np.float64)
        self.arrived_credit = np.zeros(n, dtype=int)
        self.departed_credit = np.zeros(n, dtype=int)
        self.partial_left = np.zeros(n, dtype=bool)
        self.released = np.zeros(n, dtype=bool)
        self.day_off = False
        self.prewarm_water_target = self.HOT_WATER_IDLE
        self.peak = 0.0
        self.daily_peak = 0.0
        self.leaving = False
        self.sense_dead = False
        self.samples = []

        # Online cooling/heating regime tracker for Night Flush safety
        self.recent_cool_ewma = 0.0
        self.recent_heat_ewma = 0.0

        self.stats = {
            "arrivals_seen": 0,
            "arrivals_credited": 0,
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
            "night_flush_ahu_steps": 0,
            "zero_oa_coheat_ahu_steps": 0,
            "mode_sep_mixed_fallback_steps": 0,
            "off_neglect_saved_steps": 0,
            "ahu_on_steps": 0,
            "ahu_off_steps": 0,
            "shortfall_k": 0.0,
            "guarded_steps": 0,
        }

    def _kelvin(self, value, key, default):
        value = float(value)
        if 150.0 < value < 450.0:
            return value
        info = self.obs_norm.get(key, {})
        mean = float(info.get("sample_mean", default))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 1.0)))))
        value = value * std + mean
        return value if np.isfinite(value) and 150.0 < value < 450.0 else default

    def _zone_temperatures(self, obs):
        info = self.obs_norm.get("zone_air_temperature_sensor", {})
        mean = float(info.get("sample_mean", 295.0))
        std = float(info.get("sample_std", math.sqrt(float(info.get("sample_variance", 25.0)))))
        raw = obs[self.temp_col]
        value = np.where((raw > 150.0) & (raw < 450.0), raw, raw * std + mean)
        backup = self.seen if self.seen is not None else np.full(self.nz, 295.0)
        return np.where(np.isfinite(value) & (value > 150.0) & (value < 450.0), value, backup)

    def _occupant_count(self, obs):
        if self.count_col is None:
            return None
        raw = float(obs[self.count_col])
        if not np.isfinite(raw):
            return None
        if raw < -0.01:
            unnorm = raw * 126.0 + 125.0
            if abs(unnorm - round(unnorm)) < 1e-2 and unnorm >= -0.05:
                return float(max(0, int(round(unnorm))))
            return None
        if abs(raw - round(raw)) <= 1e-4:
            return float(max(0, int(round(raw))))
        return max(0.0, raw)

    def _clock(self, obs):
        hour = (self.day_start + self.k / 12.0) % 24.0
        day = None
        if "hod_sin_000" in self.col and "hod_cos_000" in self.col:
            hour = (math.atan2(obs[self.col["hod_sin_000"]], obs[self.col["hod_cos_000"]]) % (2 * math.pi)) * 12 / math.pi
        if "dow_sin_000" in self.col and "dow_cos_000" in self.col:
            day = int(round((math.atan2(obs[self.col["dow_sin_000"]], obs[self.col["dow_cos_000"]]) % (2 * math.pi)) * 7 / (2 * math.pi))) % 7
        return hour, day

    def _hours_to_start(self, hour, day):
        if day is None:
            diff = (self.day_start - hour) % 24.0
            return 0.0 if diff > 23.96 else diff
        if day <= 4 and hour <= self.day_start + 0.03:
            return max(0.0, self.day_start - hour)
        tomorrow = (day + 1) % 7
        if tomorrow <= 4:
            return 24.0 - hour + self.day_start
        return 99.0

    def _reward_rates(self, hour, day):
        """Return exact (elec_weight, comfort_gas_w_per_k_per_ahu) at (hour, day)."""
        h_idx = int(math.floor(hour)) % 24
        is_weekend = (day is not None) and (day >= 5)
        p_e = float(self.WEEKEND_ELEC_PRICE[h_idx] if is_weekend else self.WEEKDAY_ELEC_PRICE[h_idx])
        c_e = float(self.ELEC_CARBON_KG_PER_KWH[h_idx])
        p_g = self.GAS_PRICE_PER_KWH
        c_g = self.GAS_CARBON_KG_PER_KWH

        d_cost = self.C_ELEC_KW_PER_AHU * p_e + self.C_GAS_KW_PER_AHU * p_g
        d_carb = self.C_ELEC_KW_PER_AHU * c_e + self.C_GAS_KW_PER_AHU * c_g

        alpha_e = (self.ENERGY_WEIGHT * p_e / d_cost + self.CARBON_WEIGHT * c_e / d_carb) / 1000.0
        alpha_g = (self.ENERGY_WEIGHT * p_g / d_cost + self.CARBON_WEIGHT * c_g / d_carb) / 1000.0

        elec_weight = alpha_e / max(alpha_g, 1e-12)
        comfort_base_per_ahu = (self.PROD_WEIGHT / self.PROD_DEV_REF) / max(alpha_g, 1e-12)
        return elec_weight, comfort_base_per_ahu

    def _encode(self, key, value, low, high):
        info = self.act_norm.get(key, {})
        lo = float(info.get("min_native_value", low))
        hi = float(info.get("max_native_value", high))
        nlo = float(info.get("min_normalized_value", -1.0))
        nhi = float(info.get("max_normalized_value", 1.0))
        value = np.clip(value, lo, hi)
        return nlo + (value - lo) * (nhi - nlo) / max(hi - lo, 1e-9)

    def _step_model(self, temperature, record, load):
        conductance, supply, coil = record[0], record[1], record[2]
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * record[4] + load)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading):
        self.innovation = None
        self.sensitivity = None
        self.mode_changed = False
        if self.mass is None:
            self.mass = reading.copy()
        else:
            self.mass = self.mass + self.MASS_RATE * (reading - self.mass)
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            total = self._mode_load(record[3])
            predicted = self._step_model(self.seen, record, total)
            error = np.clip(reading - predicted, -3.0, 3.0)
            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.innovation = error
            self.sensitivity = 1.0 / stiffness
            self.noise = 0.94 * self.noise + 0.06 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            self.mode_changed = changed
            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * error * stiffness, 0.0, 40.0 * self.area)
            else:
                self.load = self.load + self.DISTURBANCE_RATE * error * stiffness
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + total
            self.gain = np.clip(
                self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling)) * drive / (drive * drive + 400.0 ** 2),
                0.35 * self.gain0,
                3.0 * self.gain0,
            )
        self.seen = reading.copy()

    def _capacity(self):
        return max(1, int(math.ceil(self.peak / max(1, self.nz) - 1e-9)))

    def _rebalance_occ_est(self, target_total, cap):
        if target_total <= 0.0:
            self.occ_est[:] = 0.0
            return
        self.occ_est = np.clip(self.occ_est, 0.0, float(cap))
        cur = float(np.sum(self.occ_est))
        if abs(cur - target_total) <= 1e-6:
            return
        if cur < target_total:
            room = np.maximum(float(cap) - self.occ_est, 0.0)
            r_sum = float(np.sum(room))
            if r_sum > 1e-9:
                self.occ_est += (target_total - cur) * (room / r_sum)
            else:
                self.occ_est += (target_total - cur) / max(1, self.nz)
        else:
            self.occ_est *= target_total / max(cur, 1e-9)

    def _sense(self, obs):
        if self.sense_dead or self.count_col is None:
            return
        count = self._occupant_count(obs)
        if count is None:
            self.sense_dead = True
            self.released[:] = False
            return

        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return

        if count == 0.0 and previous == 0.0:
            self.occ_est[:] = 0.0
            self.arrived_credit[:] = 0
            self.departed_credit[:] = 0
            self.partial_left[:] = False
            self.released[:] = False
            self.leaving = False
            self.day_off = False
            self.daily_peak = 0.0
            return

        self.peak = max(self.peak, count, previous)
        self.daily_peak = max(self.daily_peak, count, previous)
        cap = self._capacity()

        if float(np.sum(self.occ_est)) <= 1e-6 and previous > 0.0:
            self.occ_est[:] = previous / max(1, self.nz)

        if older is not None and previous != older:
            change = previous - older
            moved = int(round(abs(change)))
            if change > 0.0:
                self.stats["arrivals_seen"] += moved
                if self.leaving:
                    self.day_off = True
                    self.released[:] = False
                    self.partial_left[:] = False
            else:
                self.leaving = True
                self.stats["departures_seen"] += moved

            if self.innovation is not None and self.sensitivity is not None and moved > 0:
                raw = math.copysign(1.0, change) * self.innovation / (self.PERSON_W * self.sensitivity)
                surprise = raw - np.median(raw)
                for group in self.members:
                    if group.size >= 4:
                        surprise[group] = raw[group] - np.median(raw[group])

                if moved == 1 and self.nz >= 3 and change < 0.0:
                    order = np.argsort(surprise)
                    best, second = float(surprise[order[-1]]), float(surprise[order[-2]])
                    spread = 1.4826 * float(np.median(np.abs(surprise)))
                    low, high = self.OCC_SIGNATURE_RANGE
                    if low < best < high and best > 8.0 * max(spread, 1e-3) and best > 3.0 * max(second, 0.0):
                        self.samples.append(best)
                        if len(self.samples) > 400:
                            del self.samples[0]

                if len(self.samples) >= self.OCC_MIN_SAMPLES:
                    sig = float(np.median(self.samples))
                elif self.samples:
                    w_emp = len(self.samples) / float(self.OCC_MIN_SAMPLES)
                    sig = (1.0 - w_emp) * 1.0 + w_emp * float(np.median(self.samples))
                else:
                    sig = 1.0
                sig = float(np.clip(sig, 0.45, 2.00))

                people = surprise / sig
                p_spread = 1.4826 * float(np.median(np.abs(people)))

                if change < 0.0 and not self.day_off and p_spread <= self.OCC_MAX_SPREAD:
                    credit = np.zeros(self.nz, dtype=int)
                    valid = True
                    for zone in range(self.nz):
                        val = float(people[zone])
                        if val >= self.OCC_ONE[0]:
                            if val <= self.OCC_ONE[1]:
                                credit[zone] = 1
                            elif abs(val - round(val)) <= self.OCC_TWO_TOLERANCE:
                                credit[zone] = int(round(val))
                            else:
                                valid = False
                                break
                        elif val > self.OCC_GRAY:
                            valid = False
                            break

                    if valid and int(credit.sum()) == moved and not np.any(self.departed_credit + credit > cap):
                        self.departed_credit += credit
                        self.occ_est = np.maximum(0.0, self.occ_est - credit.astype(np.float64))
                        if not self.mode_changed:
                            self.load = self.load - (1.0 - self.DISTURBANCE_RATE) * self.PERSON_W * credit
                        self.stats["departures_credited"] += moved

        self._rebalance_occ_est(count, cap)

        if count <= 0.0:
            self.released[:] = (self.leaving or self.had_occ_today) and not self.day_off
            self.partial_left[:] = False
            return

        if self.day_off:
            self.released[:] = False
            self.partial_left[:] = False
            return

        rel = self.departed_credit >= cap
        self.partial_left = (self.departed_credit >= 1) & (~rel)
        self.released |= rel

    def _compute_jit_lead_hours(self, estimate, comfort_low, comfort_high, mass_now, max_flow):
        cold_gap = np.maximum(0.0, comfort_low - estimate)
        hot_gap = np.maximum(0.0, estimate - comfort_high)
        max_cold = float(np.max(cold_gap))
        max_hot = float(np.max(hot_gap))
        if max(max_cold, max_hot) <= 0.05:
            return 0.0

        g_eff = 0.55 * self.AIR_WK * max_flow
        t_mid_heat = 0.5 * (estimate + comfort_low)
        q_heat = np.maximum(
            260.0,
            g_eff * np.maximum(306.5 - t_mid_heat, 4.0) + self.load + self.coupling * (mass_now - t_mid_heat),
        )
        dt_heat = (self.gain * q_heat) / (1.0 + self.gain * (g_eff + self.coupling))
        steps_heat = float(np.max(np.where(cold_gap > 0.05, 3.2 + 1.55 * cold_gap / np.maximum(dt_heat, 0.22), 0.0)))

        t_mid_cool = 0.5 * (estimate + comfort_high)
        q_cool = np.maximum(
            260.0,
            g_eff * np.maximum(t_mid_cool - 285.5, 3.0) - self.load - self.coupling * (mass_now - t_mid_cool),
        )
        dt_cool = (self.gain * q_cool) / (1.0 + self.gain * (g_eff + self.coupling))
        steps_cool = float(np.max(np.where(hot_gap > 0.05, 2.2 + 1.30 * hot_gap / np.maximum(dt_cool, 0.22), 0.0)))

        raw_hours = (max(steps_heat, steps_cool) / 12.0) * self.lead_scale
        return float(np.clip(raw_hours, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))

    def _zone_comfort_weights(self, hour, day, now, count, comfort_base_per_ahu):
        """Exact simulator occupancy-share comfort valuation (preserving V2 gas Pareto optimality)."""
        gamma = 1.0 / (1.0 + self.gain * self.coupling)
        eff_end = self.day_end - self.STEP_HOURS
        if now:
            steps_rem = max(1.2, (eff_end - hour) * 12.0 + 1.0)
        else:
            steps_rem = 12.0
        h_eff = min(float(steps_rem), 13.0)
        horizon_mult = (1.0 - np.power(gamma, h_eff)) / np.maximum(1.0 - gamma, 1e-4)
        horizon_mult = np.clip(horizon_mult, 1.05, 2.65)

        if not now or count is None or count <= 0.0:
            return np.clip(
                comfort_base_per_ahu * (self.na / max(1.0, float(self.nz))) * horizon_mult,
                27500.0,
                33000.0,
            )

        active_mask = ~self.released
        n_active = max(1, int(np.sum(active_mask)))
        conc = min(float(self.nz) / float(n_active), 1.15)
        active_w = np.clip(
            comfort_base_per_ahu * (self.na / max(1.0, float(self.nz))) * conc * horizon_mult,
            13500.0,
            32500.0,
        )
        if self.partial_left.any():
            active_w = np.where(self.partial_left, 0.90 * active_w, active_w)
        return np.where(active_mask, active_w, 400.0)

    def _targets(self, obs, estimate, mass_now, max_flow, water, hour, day, count):
        self.prewarm_water_target = self.HOT_WATER_IDLE
        soon = bool(obs[self.soon_col] > 0.5) if self.soon_col is not None else None
        raw_now = bool(obs[self.now_col] > 0.5) if self.now_col is not None else (self.day_start <= hour < self.day_end)

        # Exact 1-step post-wait_time() simulator alignment (ZERO net extra steps!):
        # - Action at obs=05:55 (`wait_to_day_start ≈ 0.0833h`) is scored at 06:00 (COMFORT MODE!)
        # - Action at obs=18:55 (`day_end - hour ≈ 0.0833h`) is scored at 19:00 (ECO MODE!)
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
        self.was_comfort_mode = now

        eff_end = self.day_end - self.STEP_HOURS
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        if now and 0.0 < (eff_end - hour) <= 0.35:
            coast_frac = max(0.30, (eff_end - hour) / 0.35)
            margin = margin * coast_frac

        comfort_low = self.comfort[0] + margin
        comfort_high = self.comfort[1] - margin
        idle_low = np.full(self.nz, self.comfort[0] - self.SETBACK_COLD)
        idle_high = np.full(self.nz, self.comfort[1] + self.SETBACK_WARM)

        if now:
            if hour < self.day_start and wait_to_day_start <= 0.15:
                elapsed = 0.0
            else:
                elapsed = 0.0 if abs(hour - self.day_start) <= 0.04 else (hour - self.day_start) % 24.0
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
                    late = float(np.max(np.maximum(self.comfort[0] - estimate, estimate - self.comfort[1])))
                    if late > 0.25:
                        self.lead_scale = float(np.clip(self.lead_scale * 1.20, 0.80, 2.25))
                    elif self.precond_ran_today and late < 0.10:
                        self.lead_scale = float(np.clip(self.lead_scale * 0.95, 0.80, 2.25))
                    self.arrival_checked_today = True
                    self.precond_ran_today = False

            # Case A: Everyone has already departed for the day -> shut down immediately!
            if count is not None and count == 0.0 and self.had_occ_today and (self.leaving or elapsed >= 4.0):
                return idle_low, idle_high, now, False

            # Case B: Morning / holiday with zero occupants so far (only after 06:00)
            if raw_now and count is not None and count == 0.0 and not self.had_occ_today:
                if elapsed >= max(0.67, (self.expected_arrival_hour - self.day_start) + 0.50):
                    self.precond_ran_today = False
                    return idle_low, idle_high, now, False
                if elapsed >= max(0.33, (self.expected_arrival_hour - self.day_start) + 0.20):
                    standby_low = np.full(self.nz, self.comfort[0] - 0.8)
                    standby_high = np.full(self.nz, self.comfort[1] + 0.8)
                    need_guard = np.any(estimate < standby_low) or np.any(estimate > standby_high)
                    return standby_low, standby_high, now, bool(need_guard)

            low, high = comfort_low.copy(), comfort_high.copy()
            if self.OCC_ENABLED and not self.sense_dead and self.leaving:
                if self.partial_left.any():
                    half_low = self.comfort[0] + np.maximum(0.015, 0.45 * margin)
                    half_high = self.comfort[1] - np.maximum(0.015, 0.45 * margin)
                    low = np.where(self.partial_left, half_low, low)
                    high = np.where(self.partial_left, half_high, high)
                if self.released.any():
                    gone = self.released
                    low = np.where(gone, self.comfort[0] - self.OCC_RELEASE_COLD, low)
                    high = np.where(gone, self.comfort[1] + self.OCC_RELEASE_WARM, high)
                    self.stats["released_zone_steps"] += int(gone.sum())
            return low, high, now, True

        # Unoccupied / Eco hours: check Just-in-Time pre-conditioning
        if soon is not None and wait_to_day_start <= 0.96 and not soon:
            return idle_low, idle_high, now, False

        wait = wait_to_day_start + max(0.0, self.expected_arrival_hour - self.day_start)
        lead = self._compute_jit_lead_hours(estimate, comfort_low, comfort_high, mass_now, max_flow)
        if lead > 0.0 and wait <= lead:
            self.precond_ran_today = True
            steps_left = max(1.0, wait * 12.0 - 2.5)
            low = np.where(estimate < comfort_low, estimate + (comfort_low - estimate) / steps_left, comfort_low)
            high = np.where(estimate > comfort_high, estimate - (estimate - comfort_high) / steps_left, comfort_high)
            return np.minimum(low, comfort_low), np.maximum(high, comfort_high), now, True

        # Silent Tank Pre-Warm for short/medium cold mornings (without firing at 03:00 AM on deep freezes)
        cold_gaps = np.maximum(0.0, comfort_low - estimate)
        max_cold_gap = float(np.max(cold_gaps))
        mean_cold_gap = float(np.mean(cold_gaps))
        if 0.0 < lead < 1.35 and max_cold_gap > 3.5 and mean_cold_gap > 1.6 and wait <= lead + 0.30:
            desired_tank = float(np.clip(324.0 + 1.8 * max_cold_gap, 328.0, 340.0))
            if water < desired_tank - 1.0:
                tank_warmup_hours = ((desired_tank - water) / 2.5) / 12.0
                if wait <= lead + min(0.30, tank_warmup_hours):
                    self.prewarm_water_target = desired_tank

        return idle_low, idle_high, now, False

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
        mode=0,
    ):
        """Evaluate grid under mode:
        - mode ==  1: Heat-conserving mode (chiller OFF, cool dampers OFF, r=0.70 when outside <= back)
        - mode == -1: Cool-only mode (reheat coil OFF)
        - mode ==  0: Mixed mode (both allowed; fallback when both pure modes violate real comfort > 0.04 K)
        """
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
            water_cap = self.COIL_WK * math.sqrt(20.0) * np.maximum(water - supply, 0.0)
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
            cool = least * (supply - hi) > nh
            g_cool = np.where(
                supply < hi - 0.3,
                np.clip(-nh / np.maximum(hi - supply, 0.3), least, full),
                np.where(supply < temp[None, :], full, least),
            )
        else:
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
            p_req = np.clip(np.max(want_c, axis=1) ** 2, 0.0, 20.0)
            pump = self.PUMP_W_COEFF * p_req * np.sum(want_c, axis=1)
            coil_sum = coil.sum(axis=1)
        else:
            pump = np.zeros_like(fan)
            coil_sum = np.zeros_like(fan)

        comfort_cost = miss_eff @ w_comfort_group
        cost = elec_weight * (fan + chiller + pump) + coil_sum + comfort_cost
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

    def _search_mode(
        self,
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
        mode=0,
    ):
        if mode == 1:
            r_vals = np.array([self.RECIRCULATION_CAP, 0.0]) if outside > back + 0.2 else np.array([self.RECIRCULATION_CAP])
            gp, gs, gr = np.meshgrid(self.PRESSURES, np.array([305.0]), r_vals, indexing="ij")
            gp, gs, gr = gp.ravel(), gs.ravel(), gr.ravel()
        else:
            gp, gs, gr = self.grid_p, self.grid_s, self.grid_r

        c_best, c_cost, c_full, c_cond, c_sup, c_coil, c_miss, c_chill, c_after = self._eval_grid_mode(
            gp, gs, gr,
            temp, low, high, gain, tie, pull, need_low, need_high,
            back, outside, water, max_flow, elec_weight, w_comfort_group, mode=mode,
        )
        p0, s0, r0 = float(gp[c_best]), float(gs[c_best]), float(gr[c_best])

        p_fine = np.unique(np.clip(p0 * self.FINE_P_SCALES, self.PRESSURE_FLOOR, self.DESIGN_PRESSURE))
        if mode == 1:
            s_fine = np.array([305.0])
            r_fine = np.array([r0])
        else:
            s_fine = np.unique(np.clip(s0 + self.FINE_S_OFFSETS, 285.0, 305.0))
            r_fine = np.unique(np.clip(r0 + self.FINE_R_OFFSETS, 0.0, self.RECIRCULATION_CAP))
        fp, fs, fr = np.meshgrid(p_fine, s_fine, r_fine, indexing="ij")
        fp, fs, fr = fp.ravel(), fs.ravel(), fr.ravel()

        f_best, f_cost, f_full, f_cond, f_sup, f_coil, f_miss, f_chill, f_after = self._eval_grid_mode(
            fp, fs, fr,
            temp, low, high, gain, tie, pull, need_low, need_high,
            back, outside, water, max_flow, elec_weight, w_comfort_group, mode=mode,
        )
        if f_cost < c_cost:
            return (
                f_cost, float(fp[f_best]), float(fs[f_best]), float(fr[f_best]),
                f_full, f_cond, f_sup, f_coil, f_miss, f_chill, f_after,
            )
        return (
            c_cost, p0, s0, r0,
            c_full, c_cond, c_sup, c_coil, c_miss, c_chill, c_after,
        )

    def _night_flush_plan(self, group, temp, load, mass, outside, max_flow, hour, day, now, soon):
        """Calibrated Selective Night Flush with strict RC anti-overcooling guard."""
        if now or not (1.5 <= hour <= 5.25):
            return None
        wait = self._hours_to_start(hour, day)
        if not (0.65 <= wait <= 4.6):
            return None
        if soon is not None and wait <= 0.96 and not soon:
            return None

        # Normalized cooling-dominated regime gate (scales across 30-85+ zone buildings)
        min_cool_ewma = max(1200.0, 25.0 * float(self.nz))
        if self.recent_cool_ewma < min_cool_ewma or self.recent_cool_ewma < 2.2 * self.recent_heat_ewma:
            return None

        mean_mass = float(np.mean(mass))
        mean_temp = float(np.mean(temp))
        if mean_mass <= self.comfort[1] - 0.95 or mean_temp <= self.comfort[1] - 1.10:
            return None
        # COP_NF >= 2.72 * 4.5 = 12.2 at 200 Pa, recirc=0.0; allow cool desert nights >= 282.0 K
        if outside >= mean_mass - 4.5 or outside >= mean_temp - 4.5 or outside < 282.0:
            return None
        if float(np.min(temp)) <= self.comfort[0] + 1.35:
            return None

        want_flush = (temp > self.comfort[1] - 0.90) & (mass > self.comfort[1] - 0.90) & (temp > outside + 4.5)
        if int(np.sum(want_flush)) < max(1, (group.size + 1) // 2):
            return None

        damper = np.where(want_flush, 1.0, self.DAMPER_FLOOR)
        full_200 = self.AIR_WK * max_flow * math.sqrt(self.PRESSURE_FLOOR / self.DESIGN_PRESSURE)
        cond = damper * full_200

        # Exact RC 1-step post-flush + passive drift to 05:55 anti-overcooling lock
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        after_nf = (temp + gain * (cond * outside + pull)) / (1.0 + gain * (cond + tie))
        if float(np.min(after_nf)) <= self.comfort[0] + 1.20:
            return None

        floating_nf = (after_nf + gain * pull) / (1.0 + gain * tie)
        drift_per_step = np.minimum(0.0, floating_nf - after_nf)
        rem_steps = max(1.0, (wait - self.STEP_HOURS) * 12.0)
        proj_morning = after_nf + 0.75 * rem_steps * drift_per_step
        if float(np.min(proj_morning)) <= self.comfort[0] + 0.85:
            return None

        self.stats["night_flush_ahu_steps"] += 1
        return {
            "run": 1,
            "pressure": self.PRESSURE_FLOOR,
            "setpoint": 305.0,
            "recirc": 0.0,
            "damper": damper,
            "conductance": cond,
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": 0.0,
            "chiller_w": 0.0,
        }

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
    ):
        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull
        floating = (temp + gain * pull) / (1.0 + gain * tie)

        miss_lo_off = np.maximum(low - floating, 0.0)
        miss_hi_off = np.maximum(floating - high, 0.0)
        miss_off = miss_lo_off + miss_hi_off
        miss_off_eff = np.where(miss_off <= 5.0, miss_off, 5.0 + 0.2 * (miss_off - 5.0) ** 2)
        cost_off_heat = float(np.dot(
            np.where(miss_lo_off <= 5.0, miss_lo_off, 5.0 + 0.2 * (miss_lo_off - 5.0) ** 2),
            w_comfort_group,
        ))
        cost_off_cool = float(np.dot(
            np.where(miss_hi_off <= 5.0, miss_hi_off, 5.0 + 0.2 * (miss_hi_off - 5.0) ** 2),
            w_comfort_group,
        ))
        cost_off = cost_off_heat + cost_off_cool

        off = {
            "run": 0,
            "pressure": 0.0,
            "setpoint": 305.0,
            "recirc": self.RECIRCULATION_CAP,
            "damper": np.full(group.size, self.DAMPER_FLOOR),
            "conductance": np.zeros(group.size),
            "supply": np.full(group.size, outside),
            "coil": np.zeros(group.size),
            "miss": float(miss_off.sum()),
            "chiller_w": 0.0,
        }

        if not engaged:
            nf = self._night_flush_plan(group, temp, load, mass, outside, max_flow, hour, day, now, soon)
            return nf if nf is not None else off

        if cost_off <= 0.0:
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        active_group = (~self.released[group]) if now else np.ones(group.size, dtype=bool)
        c_lo_real, c_hi_real = self.comfort[0], self.comfort[1]

        # Upgrade 2: Heat-Conserving Mode Separation with Post-Step Cold-Draft / Hot-Zone Guard
        if now and np.any(active_group):
            real_lo_off = float(np.max(np.maximum(c_lo_real - floating[active_group], 0.0)))
            real_hi_off = float(np.max(np.maximum(floating[active_group] - c_hi_real, 0.0)))
            if real_lo_off > self.SIMCR_OPPOSITE_CRITICAL_K and real_hi_off > self.SIMCR_OPPOSITE_CRITICAL_K:
                chosen_mode = 0
            elif cost_off_heat >= cost_off_cool:
                chosen_mode = 1
            else:
                chosen_mode = -1
        else:
            chosen_mode = 0

        best = self._search_mode(
            temp, low, high, gain, tie, pull, need_low, need_high,
            back, outside, water, max_flow, elec_weight, w_comfort_group, mode=chosen_mode,
        )

        # Post-step active-zone real-band safety check:
        # In Cooling Mode (mode == -1), cold supply air on DAMPER_FLOOR = 0.10 can chill a 294.04 K room below 293.96 K;
        # In Heating Mode (mode == +1), locked cool dampers can leave a sunny room above 297.04 K.
        # Fall back to mode = 0 ONLY when post-step real comfort violation > 0.04 K!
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
                    back, outside, water, max_flow, elec_weight, w_comfort_group, mode=0,
                )
                chosen_mode = 0
                self.stats["mode_sep_mixed_fallback_steps"] += 1

        (
            best_cost, best_p, best_s, best_r,
            best_full, best_cond, best_sup, best_coil, best_miss, best_chill, best_after,
        ) = best

        # Upgrade 3: AHU-OFF anti-neglect check on real comfort band `[comfort[0], comfort[1]]`
        if cost_off <= best_cost:
            if now and np.any(active_group):
                max_real_viol_off = float(np.max(np.maximum(
                    c_lo_real - floating[active_group],
                    floating[active_group] - c_hi_real,
                )))
                max_real_viol_on = float(np.max(np.maximum(
                    c_lo_real - best_after[active_group],
                    best_after[active_group] - c_hi_real,
                )))
                if (
                    max_real_viol_off > self.OFF_NEGLECT_REAL_VIOL_K
                    and max_real_viol_on < max_real_viol_off - 0.08
                    and best_cost < 1.35 * cost_off
                ):
                    self.stats["off_neglect_saved_steps"] += 1
                else:
                    return off
            else:
                return off

        # Upgrade 1: Zero-OA-Tax Floor Micro Co-Heating in cold weather (`back - outside >= 14 K`, Heating Mode)
        eff_end = self.day_end - self.STEP_HOURS
        rem = max(0.0, eff_end - hour) if now else 0.0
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
            cand = active_group & cooling_drift & (floating < target_h)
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

    def get_action(self, obs):
        try:
            action = self._decide(obs)
            self.last_action = action
            return action
        except Exception:
            self.stats["guarded_steps"] = self.stats.get("guarded_steps", 0) + 1
            self.k += 1
            if getattr(self, "last_action", None) is not None:
                return self.last_action
            continuous = np.zeros(self.n_continuous, dtype=np.float32)
            continuous[self.valve_slot] = -1.0
            return {
                "continuous_action": continuous,
                "discrete_action": np.ones(self.n_discrete, dtype=np.int32),
            }

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        hour, day = self._clock(obs)
        count = self._occupant_count(obs)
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

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        water = self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0) if self.water_col is not None else 330.0

        low, high, now, engaged = self._targets(obs, estimate, mass_now, max_flow, water, hour, day, count)
        elec_weight, comfort_base_per_ahu = self._reward_rates(hour, day)
        w_comfort = self._zone_comfort_weights(hour, day, now, count, comfort_base_per_ahu)

        load = self._mode_load(now_flag)
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)
        total_chiller_w = 0.0

        for a, group in enumerate(self.members):
            if not group.size:
                continue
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
                engaged,
                elec_weight,
                w_comfort[group],
                hour,
                day,
                now,
                soon_flag,
            )
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            total_chiller_w += plan["chiller_w"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0)
            continuous[self.pressure_slot[a]] = self._encode(f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0)
            continuous[self.recirc_slot[a]] = self._encode(f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0)
            continuous[self.damper_slot[group]] = self._encode("supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0)
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        active_heat = coil > self.COIL_DEADBAND_W
        lift = np.maximum(water - supply, 1.0)
        want = np.where(active_heat, coil / (self.COIL_WK * lift), 0.0)
        pressure = float(np.clip(np.max(want) ** 2 * self.PUMP_SAFETY, 0.0, 20.0)) if np.any(active_heat) else 0.0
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

        # Update daytime cooling vs heating regime trackers for Night Flush safety
        if now:
            self.recent_cool_ewma = 0.992 * self.recent_cool_ewma + 0.008 * (total_chiller_w * self.COOLING_COP)
            self.recent_heat_ewma = 0.992 * self.recent_heat_ewma + 0.008 * float(np.sum(delivered))

        # Smart Energy-Aware Boiler Setpoint Control
        if self.water_slot:
            eff_end = self.day_end - self.STEP_HOURS
            hours_rem = max(0.0, eff_end - hour) if now else 0.0
            outside_mean = float(np.mean(outside)) if outside.size > 0 else 290.0
            if self.heat_clock == 0:
                total_coil_kw = float(np.sum(coil)) / 1000.0
                stored_kwh = self.TANK_KWH_PER_K * max(0.0, water - 316.0)
                can_harvest_tank = (
                    now
                    and outside_mean > 266.0
                    and 0.0 < hours_rem <= 0.55
                    and stored_kwh >= 1.35 * total_coil_kw * hours_rem
                )
                ref_bar = self.COAST_PUMP_BAR if can_harvest_tank else self.DESIGN_PUMP_BAR
                margin_k = 0.4 if can_harvest_tank else 1.0
                req_water = float(np.max(np.where(
                    active_heat,
                    supply + coil / (self.COIL_WK * math.sqrt(ref_bar)) + margin_k,
                    self.HOT_WATER_IDLE,
                )))
                min_floor = self.HOT_WATER_IDLE if can_harvest_tank else self.HOT_WATER_MIN
                req_water = float(np.clip(req_water, min_floor, self.HOT_WATER_MAX))
                if req_water >= self.water_target:
                    self.water_target = req_water
                elif can_harvest_tank:
                    self.water_target = self.HOT_WATER_IDLE
                else:
                    self.water_target = 0.72 * self.water_target + 0.28 * req_water
            elif self.prewarm_water_target > self.HOT_WATER_IDLE:
                self.water_target = self.prewarm_water_target
            elif self.heat_clock < self.WATER_IDLE_STEPS and now:
                self.water_target = max(self.HOT_WATER_IDLE, 0.84 * self.water_target + 0.16 * self.HOT_WATER_IDLE)
            else:
                self.water_target = self.HOT_WATER_IDLE
            continuous[self.water_slot[0]] = self._encode("supply_water_temperature_setpoint", self.water_target, 310.0, 350.0)

        if len(self.pressure_slot) > self.na:
            continuous[self.pressure_slot[-1]] = self._encode("differential_pressure_setpoint", pressure, 0.0, 20.0)

        self.applied.append((conductance, supply, delivered, now_flag, mass_now))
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

    def experiment_diagnostics(self):
        return {
            **{"v2_5_" + key: value for key, value in self.stats.items()},
            "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
            "occupancy_capacity": self._capacity(),
            "expected_arrival_hour": self.expected_arrival_hour,
            "lead_scale": self.lead_scale,
        }
