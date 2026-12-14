"""Modular Breakthrough Physics, Thermal-Storage & Probabilistic Occupancy Policy (V4).

Pure NumPy / stdlib implementation (`numpy`, `math`, `re`) with zero external
dependencies and zero simulator-internal access, developed cleanly on top of
`RefinedBreakthroughPolicy` (`my_policy_v2_5.py`) with 4 modular ablation flags:

1. `enable_gen_fix` (Module #3 — Generalization & Exact Physics Alignment):
   - Sticky episode-wide `num_occupants` normalizer detection (`C = 125` or any
     `C > 0` inferred when empty `raw < -0.1`) so buildings with `124..500+`
     occupants decode to exact integers without ever triggering false `count=0`
     midday shutdowns or `day_off` lockouts.
   - Live reading of `VAV_*_zone_air_{heating,cooling}_temperature_setpoint_sensor`,
     `meta["holidays"]`, `meta["eco_temp_window"]`, and dynamic `act_norm` limits.
   - Ambient-inferred seasonal natural gas pricing (`6.69-9.02 $/MMBtu` matching
     `natural_gas_energy_cost.py`) and proportional cooling damper sizing when
     `supply >= hi - 0.3`.

2. `enable_pump_boiler_u` (Module #5 — Online Envelope `U_z`, Shared Pump & Tank Harvest):
   - Online per-zone exterior conductance `ua_z` (`W/K`) learning (separating
     `ua_z * (T_out - T_z)` from internal load so high-`U` leaky envelopes like
     `U = 2.08` adapt overnight and clean up `70 W` occupancy residuals).
   - Building-wide shared hot-water pump differential pressure optimizer
     (`P_pump` across all `K` AHUs vs bottleneck-zone shortfall).
   - Universal end-of-day `1.5 m^3` boiler tank heat harvest (removing the
     `outside_mean > 266 K` block so subarctic `-42 C` buildings also coast the
     tank down safely in the final 35 minutes).

3. `enable_precool` (Module #2 — Pre-12:00 Thermal-Mass Pre-Cooling MPC):
   - Conditional morning free-economizer (`06:00-11:55`) and pre-peak TOU
     mechanical (`09:15-11:55`) slab/wall pre-cooling (`down to ~294.3-295.2 K`)
     priced via marginal peak-arbitrage value `w_precool` so `P_st` never spikes
     above `200-250 Pa`, coasting through `12:00-18:00` (`20c` + peak carbon).

4. `enable_occ_gating` (Module #1 + #4 — Bidirectional `p_z(t)` & AHU/P_st Gating):
   - Tracks per-zone expected occupancy `occ_est[z]` (`sum(occ_est) == N(t)`)
     combining morning arrival (`change > 0`) likelihoods, continuous internal
     load excess (`70 W/person` after `ua_z` subtraction), and 1-person-capable
     afternoon departures (breaking the `cap = 2` lockout).
   - Applies tiered 90th-percentile morning pre-heat, fast-recovery (`<= 0.36 K`)
     un-arrived morning buffer, and `p_z`-weighted comfort valuation to gate off
     nearly-empty AHUs and prevent 1 low-`p_z` corner zone from spiking `P_st`.
"""

import math
import re
import numpy as np


def _natural(text):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text))]


class BreakthroughV4Policy:
    name = "breakthrough_physics_v4"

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
    GAS_PRICE_DEFAULT_PER_KWH = 7.55 / 293.07107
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

    # Thermal RC & Envelope observer constants (100% V2.5 parity baseline + zero-shock nighttime UA)
    ZONE_J_PER_M2K = 3620.0
    MASS_W_PER_M2K = 8.0
    UA_MAX_W_PER_M2K = 0.45
    UA_NIGHT_RATE = 0.015
    MASS_RATE = 0.022
    GAIN_STEP_W_PER_M2 = 8.0
    BASE_MARGIN = 0.015
    MARGIN_SIGMA = 0.75
    MAX_MARGIN = 0.10
    DISTURBANCE_RATE = 0.50
    GAIN_RATE = 0.04
    SETBACK_COLD = 12.0
    SETBACK_WARM = 10.0

    # Smart hot water plant parameters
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

    # Mode Separation & Zero-OA-Tax Floor Co-Heating
    SIMCR_OPPOSITE_CRITICAL_K = 0.04
    ZERO_OA_MICRO_K = 0.18
    ZERO_OA_MIN_DELTA_K = 14.0
    ZERO_OA_MAX_BAR = 5.5
    ZERO_OA_TAPER_HOURS = 0.75
    OFF_NEGLECT_REAL_VIOL_K = 0.22

    # Coarse-to-Fine AHU optimization grids
    PRESSURES = np.array([200.0, 250.0, 320.0, 420.0, 560.0, 750.0, 1000.0, 1350.0, 1700.0, 2000.0])
    SETPOINTS = np.array([285.0, 286.5, 288.0, 289.5, 291.0, 293.0, 295.0, 297.0, 299.5, 302.0, 305.0])
    RECIRCULATIONS = np.array([0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.0])

    FINE_P_SCALES = np.array([0.75, 0.88, 1.0, 1.12, 1.25])
    FINE_S_OFFSETS = np.array([-1.2, -0.5, 0.0, 0.5, 1.2])
    FINE_R_OFFSETS = np.array([-0.08, -0.04, 0.0, 0.04, 0.08])

    # Occupancy sensing & bidirectional probabilistic gating parameters
    OCC_ENABLED = True
    OCC_ONE = (0.62, 1.50)
    OCC_TWO_TOLERANCE = 0.42
    OCC_GRAY = 0.45
    OCC_MAX_SPREAD = 0.30
    OCC_MIN_SAMPLES = 5
    OCC_SIGNATURE_RANGE = (0.30, 3.00)
    OCC_RELEASE_COLD = 3.0
    OCC_RELEASE_WARM = 10.0

    def __init__(
        self,
        building_meta_data,
        action_spec=None,
        *,
        enable_gen_fix: bool = True,
        enable_pump_boiler_u: bool = True,
        enable_precool: bool = True,
        enable_occ_gating: bool = True,
    ):
        self.enable_gen_fix = bool(enable_gen_fix)
        self.enable_pump_boiler_u = bool(enable_pump_boiler_u)
        self.enable_precool = bool(enable_precool)
        self.enable_occ_gating = bool(enable_occ_gating)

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
        self.heat_sp_col = np.array([
            self.col.get(f"{z}_zone_air_heating_temperature_setpoint_sensor", -1)
            for z in self.zones
        ])
        self.cool_sp_col = np.array([
            self.col.get(f"{z}_zone_air_cooling_temperature_setpoint_sensor", -1)
            for z in self.zones
        ])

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
        raw_holidays = meta.get("holidays")
        self.holidays = set(int(h) for h in raw_holidays) if raw_holidays else set()
        self.day_start = float(meta.get("morning_start_hour", 6))
        self.day_end = float(meta.get("evening_start_hour", 19))
        self.area = self._floor_areas(meta.get("zone_map"))

        # Dynamic native action bounds fallback-safe lookup
        sat_info = self.act_norm.get(f"{self.ahus[0]}_supply_air_temperature_setpoint", {}) if self.ahus else {}
        self.sat_min = float(sat_info.get("min_native_value", 285.0))
        self.sat_max = float(sat_info.get("max_native_value", 305.0))
        pst_info = self.act_norm.get(f"{self.ahus[0]}_supply_air_static_pressure_setpoint", {}) if self.ahus else {}
        self.pst_max = float(pst_info.get("max_native_value", self.DESIGN_PRESSURE))
        wat_info = self.act_norm.get("supply_water_temperature_setpoint", {})
        self.wat_min = float(wat_info.get("min_native_value", self.HOT_WATER_IDLE))
        self.wat_max = float(wat_info.get("max_native_value", self.HOT_WATER_MAX))
        dp_info = self.act_norm.get("differential_pressure_setpoint", {})
        self.dp_max = float(dp_info.get("max_native_value", 20.0))

        setpoints = np.clip(self.SETPOINTS, self.sat_min, self.sat_max)
        pressures = np.clip(self.PRESSURES, self.PRESSURE_FLOOR, self.pst_max)
        p, s, r = np.meshgrid(pressures, setpoints, self.RECIRCULATIONS, indexing="ij")
        self.grid_p, self.grid_s, self.grid_r = p.ravel(), s.ravel(), r.ravel()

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
        self.base_load = np.zeros(n)
        self.base_load_ready = np.zeros(n, dtype=bool)
        self.coupling = self.MASS_W_PER_M2K * self.area
        self.ua = np.zeros(n)
        self.mass = None
        self.mode_step = self.GAIN_STEP_W_PER_M2 * self.area
        self.noise = np.full(n, 0.025)
        self.seen = None
        self.applied = []
        self.last_flow = np.full(n, 0.1)
        self.heat_clock = 10 ** 6
        self.water_target = self.wat_min

        # Sticky num_occupants normalizer state (Module #3)
        self.occ_norm_locked = False
        self.occ_norm_c = 0.0
        self.prev_raw_occ = None

        # Seasonal & daily ambient tracking (Module #3 & #2)
        self.ambient_ewma = None
        self.morning_tout_min = 295.0
        self.daily_tout_max_ewma = 295.0
        self.today_tout_max = -1.0

        # Online arrival & Just-in-Time pre-conditioning state
        self.lead_scale = 1.0
        self.expected_arrival_hour = self.day_start
        self.observed_arrivals = []
        self.early_occ_frac_ewma = 0.12
        self.early_occ_sampled_today = False
        self.arrival_checked_today = False
        self.had_occ_today = False
        self.was_comfort_mode = False
        self.precond_ran_today = False
        self.prewarm_water_target = self.wat_min

        # Bidirectional per-zone occupancy estimator state (Module #1 + #4)
        self.mode_changed = False
        self.innovation = None
        self.sensitivity = None
        self.count_1 = None
        self.count_2 = None
        self.occ_est = np.zeros(n, dtype=np.float64)
        self.peak_occ_est_today = np.zeros(n, dtype=np.float64)
        self.arrived_credit = np.zeros(n, dtype=int)
        self.departed_credit = np.zeros(n, dtype=int)
        self.last_depart_step = np.full(n, -100, dtype=int)
        self.partial_left = np.zeros(n, dtype=bool)
        self.released = np.zeros(n, dtype=bool)
        self.single_zone_released = np.zeros(n, dtype=bool)
        self.day_off = False
        self.peak = 0.0
        self.daily_peak = 0.0
        self.leaving = False
        self.sense_dead = False
        self.samples = []

        # Online cooling/heating regime tracker for Night Flush & Pre-Cooling
        self.recent_cool_ewma = 0.0
        self.recent_heat_ewma = 0.0
        self.precool_active_bonus = 0.0
        self.precool_target_shift = 0.0

        self.stats = {
            "arrivals_seen": 0,
            "arrivals_credited": 0,
            "departures_seen": 0,
            "departures_credited": 0,
            "released_zone_steps": 0,
            "single_released_zone_steps": 0,
            "morning_buffer_zone_steps": 0,
            "precool_ahu_steps": 0,
            "night_flush_ahu_steps": 0,
            "pump_coordinated_steps": 0,
            "tank_harvest_steps": 0,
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

    def _live_comfort_bounds(self, obs, raw_now):
        """Read live zone heating/cooling setpoint sensors when in comfort mode (Module #3)."""
        c_lo, c_hi = self.comfort[0], self.comfort[1]
        if not self.enable_gen_fix or not raw_now or self.k < 1:
            return c_lo, c_hi
        if np.all(self.heat_sp_col >= 0) and np.all(self.cool_sp_col >= 0):
            h_raw = float(np.median(obs[self.heat_sp_col]))
            c_raw = float(np.median(obs[self.cool_sp_col]))
            if 285.0 < h_raw < c_raw < 310.0 and (c_raw - h_raw) <= 6.5:
                return h_raw, c_raw
        return c_lo, c_hi

    def _occupant_count(self, obs):
        if self.count_col is None:
            return None
        raw = float(obs[self.count_col])
        if not np.isfinite(raw):
            return None

        if not self.enable_gen_fix:
            # Legacy V2.5 decoder (kept strictly for clean ablation when enable_gen_fix=False)
            if raw < -0.01:
                unnorm = raw * 126.0 + 125.0
                if abs(unnorm - round(unnorm)) < 1e-2 and unnorm >= -0.05:
                    return float(max(0, int(round(unnorm))))
                return None
            if abs(raw - round(raw)) <= 1e-4:
                return float(max(0, int(round(raw))))
            return max(0.0, raw)

        # Module #3: Exact sticky decoder for `raw = (N - C) / (C + 1)` across ALL N = 0..1000+
        if not self.occ_norm_locked:
            if raw < -1e-4:
                # Standard C = 125 check first (catches ALL negative N=0..124 under C=125, down to -0.0079365!)
                u125 = raw * 126.0 + 125.0
                if abs(u125 - round(u125)) < 1e-2 and u125 >= -0.05:
                    self.occ_norm_c = 125.0
                    self.occ_norm_locked = True
                elif raw < -0.50 and raw > -0.9995:
                    # Generic C inference from empty building `raw_0 = -C / (C + 1)`
                    c_est = round(-raw / max(1.0 + raw, 1e-6))
                    if c_est >= 10:
                        u_c = raw * (c_est + 1.0) + c_est
                        if abs(u_c - round(u_c)) < 1e-2:
                            self.occ_norm_c = float(c_est)
                            self.occ_norm_locked = True
            elif abs(raw - round(raw)) > 1e-3:
                # Non-integer positive value (e.g. episode started directly with N > C!)
                u125 = raw * 126.0 + 125.0
                if abs(u125 - round(u125)) < 1e-2:
                    self.occ_norm_c = 125.0
                    self.occ_norm_locked = True
                elif self.prev_raw_occ is not None:
                    step_diff = abs(raw - self.prev_raw_occ)
                    if 1e-4 < step_diff < 0.25:
                        inv = round(1.0 / step_diff) - 1
                        if inv >= 10:
                            u_c = raw * (inv + 1.0) + inv
                            if abs(u_c - round(u_c)) < 1e-2:
                                self.occ_norm_c = float(inv)
                                self.occ_norm_locked = True
            elif raw >= 2.99 and abs(raw - round(raw)) <= 1e-4:
                # Raw integer >= 3 proves unnormalized C = 0.0
                self.occ_norm_c = 0.0
                self.occ_norm_locked = True

        self.prev_raw_occ = raw

        if self.occ_norm_locked and self.occ_norm_c > 0.0:
            c = self.occ_norm_c
            unnorm = raw * (c + 1.0) + c
            return float(max(0, int(round(unnorm))))

        if abs(raw - round(raw)) <= 1e-4 and raw >= -1e-4:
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

    def _gas_price_per_kwh(self):
        """Seasonal natural gas price ($/kWh) matching EIA monthly curve in simulator (Module #3)."""
        if not self.enable_gen_fix or self.ambient_ewma is None:
            return self.GAS_PRICE_DEFAULT_PER_KWH
        # Smooth seasonal mapping: <= 270 K (-3C, Dec-Feb) -> ~8.75 $/MMBtu; >= 296 K (May-Aug) -> ~6.80 $/MMBtu
        frac_warm = float(np.clip((self.ambient_ewma - 270.0) / 26.0, 0.0, 1.0))
        mmbtu_usd = 8.75 - (8.75 - 6.80) * frac_warm
        return mmbtu_usd / 293.07107

    def _reward_rates(self, hour, day):
        """Return exact (elec_weight, comfort_gas_w_per_k_per_ahu) at (hour, day)."""
        h_eval = ((hour + self.STEP_HOURS) % 24.0) if self.enable_gen_fix else hour
        h_idx = int(math.floor(h_eval + 1e-6)) % 24
        is_weekend = (day is not None) and (day >= 5)
        p_e = float(self.WEEKEND_ELEC_PRICE[h_idx] if is_weekend else self.WEEKDAY_ELEC_PRICE[h_idx])
        c_e = float(self.ELEC_CARBON_KG_PER_KWH[h_idx])
        p_g = self._gas_price_per_kwh()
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

    def _zone_outside_array(self, outside_per_ahu):
        return outside_per_ahu[self.zone_ahu]

    def _step_model(self, temperature, record, load):
        conductance, supply, coil, _mode, mass_rec = record[0], record[1], record[2], record[3], record[4]
        if self.enable_pump_boiler_u and len(record) >= 6:
            z_out = record[5]
            return (
                temperature
                + self.gain * (coil + conductance * supply + self.coupling * mass_rec + self.ua * z_out + load)
            ) / (1.0 + self.gain * (conductance + self.coupling + self.ua))
        return (temperature + self.gain * (coil + conductance * supply + self.coupling * mass_rec + load)) / (
            1.0 + self.gain * (conductance + self.coupling)
        )

    def _mode_load(self, mode):
        return self.load + (self.mode_step if mode else 0.0)

    def _observe(self, reading, z_outside_now, count_now):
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
            ua_term = self.ua if (self.enable_pump_boiler_u and len(record) >= 6) else 0.0
            stiffness = (1.0 + self.gain * (record[0] + self.coupling + ua_term)) / self.gain
            self.innovation = error
            # Preserve exact V2.5 sensitivity scale for 70 W `_sense()` signature calibration
            stiffness_sense = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            self.sensitivity = 1.0 / stiffness_sense
            self.noise = 0.94 * self.noise + 0.06 * np.minimum(np.abs(error), 1.0)
            changed = len(self.applied) >= 3 and self.applied[-3][3] != record[3]
            self.mode_changed = changed
            q_err = error * stiffness

            if changed:
                sign = 1.0 if record[3] else -1.0
                self.mode_step = np.clip(self.mode_step + 0.5 * sign * q_err, 0.0, 40.0 * self.area)
            else:
                is_empty_night = (count_now is not None and count_now <= 0.0) and (not record[3])
                if self.enable_pump_boiler_u and len(record) >= 6:
                    dt_env = record[5] - predicted
                    if is_empty_night and np.any(np.abs(dt_env) >= 10.0):
                        # Module #5: Zero-shock nighttime exterior `ua_z` adaptation with diurnal-swing decay
                        env_mask = np.abs(dt_env) >= 10.0
                        denom = dt_env * dt_env + (16.0 ** 2)
                        delta_ua = np.where(env_mask, self.UA_NIGHT_RATE * q_err * dt_env / denom, 0.0)
                        ua_new = np.clip(self.ua + delta_ua, 0.0, self.UA_MAX_W_PER_M2K * self.area)
                        absorbed_w = (ua_new - self.ua) * dt_env
                        self.ua = ua_new
                        self.load = self.load + self.DISTURBANCE_RATE * q_err - absorbed_w
                    elif np.any(self.ua > 0.0) and np.any(dt_env > -6.0):
                        # Gently decay nighttime UA during warm sunny daytime swings (e.g. Denver +16C afternoons)
                        ua_new = np.where(dt_env > -6.0, 0.985 * self.ua, self.ua)
                        absorbed_w = (ua_new - self.ua) * dt_env
                        self.ua = ua_new
                        self.load = self.load + self.DISTURBANCE_RATE * q_err - absorbed_w
                    else:
                        self.load = self.load + self.DISTURBANCE_RATE * q_err
                else:
                    self.load = self.load + self.DISTURBANCE_RATE * q_err

                # Track unoccupied internal load baseline per zone for post-departure 70 W verification
                if count_now is not None and count_now <= 0.0:
                    self.base_load = np.where(
                        self.base_load_ready,
                        0.92 * self.base_load + 0.08 * self.load,
                        self.load,
                    )
                    self.base_load_ready[:] = True

            env_drive = (self.ua * (record[5] - predicted)) if (self.enable_pump_boiler_u and len(record) >= 6) else 0.0
            drive = record[2] + record[0] * (record[1] - predicted) + self.coupling * (record[4] - predicted) + env_drive + total
            self.gain = np.clip(
                self.gain + self.GAIN_RATE * error * (1.0 + self.gain * (record[0] + self.coupling + ua_term)) * drive / (drive * drive + 400.0 ** 2),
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
        max_cap = np.full(self.nz, float(cap))
        if self.enable_occ_gating:
            # Confirmed released zones stay pinned near 0
            gone = self.released | self.single_zone_released
            max_cap = np.where(gone, 0.0, max_cap)
            if float(np.sum(max_cap)) < target_total:
                # Safety valve if total occupants exceed remaining un-released capacity
                self.single_zone_released[:] = False
                max_cap = np.where(self.released, 0.0, float(cap))
                if float(np.sum(max_cap)) < target_total:
                    self.released[:] = False
                    max_cap[:] = float(cap)

        self.occ_est = np.clip(self.occ_est, 0.0, max_cap)
        cur = float(np.sum(self.occ_est))
        if abs(cur - target_total) <= 1e-6:
            return
        if cur < target_total:
            room = np.maximum(max_cap - self.occ_est, 0.0)
            r_sum = float(np.sum(room))
            if r_sum > 1e-9:
                self.occ_est += (target_total - cur) * (room / r_sum)
            else:
                self.occ_est += (target_total - cur) / max(1, self.nz)
        else:
            self.occ_est *= target_total / max(cur, 1e-9)

    def _sense(self, obs, hour):
        if self.sense_dead or self.count_col is None:
            return
        count = self._occupant_count(obs)
        if count is None:
            self.sense_dead = True
            self.released[:] = False
            self.single_zone_released[:] = False
            return

        previous, older = self.count_1, self.count_2
        self.count_2, self.count_1 = previous, count
        if previous is None:
            return

        if count == 0.0 and previous == 0.0:
            self.occ_est[:] = 0.0
            self.peak_occ_est_today[:] = 0.0
            self.arrived_credit[:] = 0
            self.departed_credit[:] = 0
            self.last_depart_step[:] = -100
            self.partial_left[:] = False
            self.released[:] = False
            self.single_zone_released[:] = False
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
                    self.single_zone_released[:] = False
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

                # Harvest clean 1-person 70 W signatures from afternoon departures (exact V2.5 calibration)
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

                if self.enable_occ_gating and change > 0.0 and not self.mode_changed:
                    credit_arr = np.zeros(self.nz, dtype=int)
                    valid_arr = p_spread <= 0.34
                    if valid_arr:
                        for zone in range(self.nz):
                            val = float(people[zone])
                            if val >= self.OCC_ONE[0]:
                                if val <= self.OCC_ONE[1]:
                                    credit_arr[zone] = 1
                                elif abs(val - round(val)) <= self.OCC_TWO_TOLERANCE:
                                    credit_arr[zone] = int(round(val))
                                else:
                                    valid_arr = False
                                    break
                            elif val > self.OCC_GRAY:
                                valid_arr = False
                                break
                    if valid_arr and int(credit_arr.sum()) == moved and not np.any(self.arrived_credit + credit_arr > cap):
                        self.arrived_credit += credit_arr
                        self.occ_est = np.minimum(float(cap), self.occ_est + credit_arr.astype(np.float64))
                        self.load = self.load + (1.0 - self.DISTURBANCE_RATE) * self.PERSON_W * credit_arr
                        self.stats["arrivals_credited"] += moved
                    elif p_spread <= 0.65:
                        beta = float(np.clip(1.45 / max(p_spread, 0.20), 0.65, 3.2))
                        headroom = np.maximum(0.05, float(cap) - self.occ_est)
                        scores = headroom * np.exp(beta * np.clip(people, -0.6, 2.4))
                        s_sum = float(np.sum(scores))
                        if s_sum > 1e-9:
                            self.occ_est = np.minimum(float(cap), self.occ_est + moved * (scores / s_sum))

                if change < 0.0 and not self.day_off:
                    credit = np.zeros(self.nz, dtype=int)
                    valid = p_spread <= self.OCC_MAX_SPREAD
                    if valid:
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
                        self.last_depart_step = np.where(credit > 0, self.k, self.last_depart_step)
                        self.occ_est = np.maximum(0.0, self.occ_est - credit.astype(np.float64))
                        if not self.mode_changed:
                            self.load = self.load - (1.0 - self.DISTURBANCE_RATE) * self.PERSON_W * credit
                        self.stats["departures_credited"] += moved
                    elif self.enable_occ_gating and p_spread <= 0.60 and not self.mode_changed:
                        beta = float(np.clip(1.50 / max(p_spread, 0.20), 0.70, 3.2))
                        weights = np.maximum(self.occ_est, 0.04) * np.exp(beta * np.clip(people, -0.6, 2.5))
                        w_sum = float(np.sum(weights))
                        if w_sum > 1e-9:
                            self.occ_est = np.maximum(0.0, self.occ_est - moved * (weights / w_sum))

        # Continuous multi-step 70 W internal-load CUSUM nudging (Module #1)
        if self.enable_occ_gating and count > 0.0 and bool(np.all(self.base_load_ready)) and not self.mode_changed:
            raw_exc = self.load - self.base_load
            for group in self.members:
                if group.size >= 4:
                    ref_w = float(np.percentile(raw_exc[group], 25))
                    p_cusum = np.clip((raw_exc[group] - ref_w) / self.PERSON_W, 0.0, float(cap))
                    self.occ_est[group] = 0.965 * self.occ_est[group] + 0.035 * p_cusum

        self._rebalance_occ_est(count, cap)
        if hour <= 13.2:
            self.peak_occ_est_today = np.maximum(self.peak_occ_est_today, self.occ_est)

        if count <= 0.0:
            self.released[:] = (self.leaving or self.had_occ_today) and not self.day_off
            self.single_zone_released[:] = False
            self.partial_left[:] = False
            return

        if self.day_off:
            self.released[:] = False
            self.single_zone_released[:] = False
            self.partial_left[:] = False
            return

        rel = self.departed_credit >= cap
        self.released |= rel
        self.single_zone_released[:] = False
        self.partial_left = (self.departed_credit >= 1) & (~self.released)

    def _compute_jit_lead_hours(self, estimate, comfort_low, comfort_high, mass_now, z_outside, max_flow):
        cold_gap = np.maximum(0.0, comfort_low - estimate)
        hot_gap = np.maximum(0.0, estimate - comfort_high)
        max_cold = float(np.max(cold_gap))
        max_hot = float(np.max(hot_gap))
        if max(max_cold, max_hot) <= 0.05:
            return 0.0

        g_eff = 0.55 * self.AIR_WK * max_flow
        t_mid_heat = 0.5 * (estimate + comfort_low)
        env_heat = (self.ua * (z_outside - t_mid_heat)) if self.enable_pump_boiler_u else 0.0
        tie_tot = self.coupling + (self.ua if self.enable_pump_boiler_u else 0.0)
        q_heat = np.maximum(
            260.0,
            g_eff * np.maximum(306.5 - t_mid_heat, 4.0) + self.load + env_heat + self.coupling * (mass_now - t_mid_heat),
        )
        dt_heat = (self.gain * q_heat) / (1.0 + self.gain * (g_eff + tie_tot))
        z_steps_heat = np.where(cold_gap > 0.05, 3.2 + 1.55 * cold_gap / np.maximum(dt_heat, 0.22), 0.0)

        t_mid_cool = 0.5 * (estimate + comfort_high)
        env_cool = (self.ua * (z_outside - t_mid_cool)) if self.enable_pump_boiler_u else 0.0
        q_cool = np.maximum(
            260.0,
            g_eff * np.maximum(t_mid_cool - 285.5, 3.0) - self.load - env_cool - self.coupling * (mass_now - t_mid_cool),
        )
        dt_cool = (self.gain * q_cool) / (1.0 + self.gain * (g_eff + tie_tot))
        z_steps_cool = np.where(hot_gap > 0.05, 2.2 + 1.30 * hot_gap / np.maximum(dt_cool, 0.22), 0.0)

        s_heat = float(np.max(z_steps_heat))
        s_cool = (
            float(min(np.max(z_steps_cool), np.percentile(z_steps_cool, 92) + 1.8))
            if (self.enable_occ_gating and self.nz >= 10)
            else float(np.max(z_steps_cool))
        )

        raw_hours = (max(s_heat, s_cool) / 12.0) * self.lead_scale
        return float(np.clip(raw_hours, self.LEAD_MIN_HOURS, self.LEAD_MAX_HOURS))

    def _zone_comfort_weights(self, hour, day, now, count, comfort_base_per_ahu, outside_mean, c_hi_real):
        """Compute per-zone comfort weights in equivalent Gas Watts / K."""
        tie_tot = self.coupling + (self.ua if self.enable_pump_boiler_u else 0.0)
        gamma = 1.0 / (1.0 + self.gain * tie_tot)
        eff_end = self.day_end - self.STEP_HOURS
        if now:
            steps_rem = max(1.2, (eff_end - hour) * 12.0 + 1.0)
        else:
            steps_rem = 12.0
        h_eff = min(float(steps_rem), 13.0)
        horizon_mult = (1.0 - np.power(gamma, h_eff)) / np.maximum(1.0 - gamma, 1e-4)
        horizon_mult = np.clip(horizon_mult, 1.05, 2.65)

        if not now or count is None or count <= 0.0:
            cold_sat = 1.12 if outside_mean < 255.0 else 1.0
            return np.clip(
                comfort_base_per_ahu * (self.na / max(1.0, float(self.nz))) * horizon_mult * cold_sat,
                27500.0,
                34500.0,
            )

        gone = (self.released | self.single_zone_released) if self.enable_occ_gating else self.released
        active_mask = ~gone
        n_active = max(1, int(np.sum(active_mask)))
        cold_sat = 1.12 if outside_mean < 255.0 else 1.0

        if not self.enable_occ_gating:
            conc = min(float(self.nz) / float(n_active), 1.15)
            active_w = np.clip(
                comfort_base_per_ahu * (self.na / max(1.0, float(self.nz))) * conc * horizon_mult * cold_sat,
                13500.0,
                34500.0,
            )
            if self.partial_left.any():
                active_w = np.where(self.partial_left, 0.90 * active_w, active_w)
            return np.where(active_mask, active_w, 400.0)

        # Module #1 + #4: Probabilistic occupancy-share weighting `s_z = E[O_z] / N(t)`
        # Shrinkage blend protects against false negatives while down-weighting low-p_z rooms
        # so 1 likely-empty corner room never triggers AHU ON or high P_st!
        unif_share = np.where(active_mask, 1.0 / float(n_active), 0.0)
        est_sum = float(np.sum(self.occ_est[active_mask]))
        if est_sum > 1e-6:
            emp_share = np.where(active_mask, self.occ_est / est_sum, 0.0)
        else:
            emp_share = unif_share

        # Conservative shrinkage blend protects occupied zones while letting low-p_z outliers skip P_st spikes
        occ_density = float(count) / max(1.0, float(self.nz))
        conf = 0.34 if occ_density < 0.45 else 0.24
        blended_share = (1.0 - conf) * unif_share + conf * emp_share
        extreme_env = (outside_mean > (c_hi_real + 7.0)) or (outside_mean < 260.0)
        rel_floor = 0.92 if outside_mean < 260.0 else (0.85 if outside_mean > (c_hi_real + 7.0) else 0.76)
        rel_mult = np.clip(blended_share * float(self.nz), rel_floor, 1.34)

        raw_w = comfort_base_per_ahu * (self.na / max(1.0, float(self.nz))) * rel_mult * horizon_mult * cold_sat
        active_w = np.clip(raw_w, 12500.0, 35500.0)
        if self.partial_left.any():
            p_w_mult = 0.90 if extreme_env else 0.84
            active_w = np.where(self.partial_left, p_w_mult * active_w, active_w)
        return np.where(active_mask, active_w, 400.0)

    def _update_precool_state(self, estimate, c_lo_real, c_hi_real, outside_mean, hour, day, now, engaged, elec_weight):
        """Module #2: Strictly Zero-Chiller High-COP Free-Economizer morning pre-cooling (COP_econ > 22)."""
        self.precool_active_bonus = 0.0
        self.precool_target_shift = 0.0
        if not self.enable_precool or not now or not engaged:
            return
        if day is not None and day >= 5:
            return
        if not (6.00 <= hour < 11.50):
            return

        min_cool_sig = max(1400.0, 28.0 * float(self.nz))
        is_cool_regime = (
            self.recent_cool_ewma >= min_cool_sig
            and self.recent_cool_ewma >= 3.5 * self.recent_heat_ewma
        )
        if not is_cool_regime:
            return
        if float(np.min(estimate)) <= c_lo_real + 1.05 or float(np.mean(estimate)) <= c_hi_real - 0.55:
            return

        # High-COP Free-Economizer pre-cool ONLY when outside air is >= 4.5 K below c_hi_real
        if 285.5 <= outside_mean <= c_hi_real - 4.5:
            self.precool_target_shift = float(np.clip(c_hi_real - max(c_lo_real + 1.00, outside_mean + 2.4), 0.25, 1.15))
            self.precool_active_bonus = 0.32 * (elec_weight / self.COOLING_COP) * (self.ZONE_J_PER_M2K * 1.15 / self.STEP_SECONDS)

    def _targets(self, obs, estimate, mass_now, z_outside, max_flow, water, hour, day, count):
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
        margin = np.clip(self.BASE_MARGIN + self.MARGIN_SIGMA * self.noise, self.BASE_MARGIN, self.MAX_MARGIN)
        if now and 0.0 < (eff_end - hour) <= 0.35:
            coast_frac = max(0.30, (eff_end - hour) / 0.35)
            margin = margin * coast_frac

        comfort_low = c_lo_real + margin
        comfort_high = c_hi_real - margin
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

            # Case A: Everyone has already departed for the day -> shut down immediately!
            if count is not None and count == 0.0 and self.had_occ_today and (self.leaving or elapsed >= 4.0):
                return idle_low, idle_high, now, False, c_lo_real, c_hi_real

            # Case B: Morning / holiday with zero occupants so far (only after 06:00)
            if raw_now and count is not None and count == 0.0 and not self.had_occ_today:
                if elapsed >= max(0.67, (self.expected_arrival_hour - self.day_start) + 0.50):
                    self.precond_ran_today = False
                    return idle_low, idle_high, now, False, c_lo_real, c_hi_real
                if elapsed >= max(0.33, (self.expected_arrival_hour - self.day_start) + 0.20):
                    standby_low = np.full(self.nz, c_lo_real - 0.8)
                    standby_high = np.full(self.nz, c_hi_real + 0.8)
                    need_guard = np.any(estimate < standby_low) or np.any(estimate > standby_high)
                    return standby_low, standby_high, now, bool(need_guard), c_lo_real, c_hi_real

            low, high = comfort_low.copy(), comfort_high.copy()

            # Module #1: Safe IN-BAND margin trim for low-probability un-arrived morning zones
            # (strictly inside `[c_lo_real + 0.006, c_hi_real - 0.006]` — ZERO steady-state Comfort penalty!)
            if (
                self.enable_occ_gating
                and not self.sense_dead
                and not self.leaving
                and count is not None
                and 0.0 < count < 0.55 * float(self.nz)
                and 0.05 <= elapsed <= 4.00
            ):
                low_prob = (self.occ_est < 0.25) & (self.arrived_credit == 0)
                if np.any(low_prob):
                    outside_mean_t = float(np.mean(z_outside)) if z_outside.size > 0 else 290.0
                    slim_m = np.maximum(0.006, 0.35 * margin)
                    if 260.0 <= outside_mean_t < (c_lo_real + 1.0):
                        low = np.where(low_prob, c_lo_real + slim_m, low)
                    if self.precool_target_shift <= 0.05 and outside_mean_t <= (c_hi_real + 2.0):
                        high = np.where(low_prob, c_hi_real - slim_m, high)
                    self.stats["morning_buffer_zone_steps"] += int(np.sum(low_prob))

            if self.OCC_ENABLED and not self.sense_dead and self.leaving:
                if self.partial_left.any():
                    outside_mean_t = float(np.mean(z_outside)) if z_outside.size > 0 else 290.0
                    extreme_t = (outside_mean_t > (c_hi_real + 7.0)) or (outside_mean_t < 260.0)
                    p_mult = (0.45 if extreme_t else 0.25) if self.enable_occ_gating else 0.45
                    p_floor = (0.015 if extreme_t else 0.006) if self.enable_occ_gating else 0.015
                    half_low = c_lo_real + np.maximum(p_floor, p_mult * margin)
                    half_high = c_hi_real - np.maximum(p_floor, p_mult * margin)
                    low = np.where(self.partial_left, half_low, low)
                    high = np.where(self.partial_left, half_high, high)
                gone = (self.released | self.single_zone_released) if self.enable_occ_gating else self.released
                if gone.any():
                    low = np.where(gone, c_lo_real - self.OCC_RELEASE_COLD, low)
                    high = np.where(gone, c_hi_real + self.OCC_RELEASE_WARM, high)
                    self.stats["released_zone_steps"] += int(self.released.sum())
                    if self.enable_occ_gating:
                        self.stats["single_released_zone_steps"] += int(self.single_zone_released.sum())
            return low, high, now, True, c_lo_real, c_hi_real

        # Unoccupied / Eco hours: check Just-in-Time pre-conditioning
        if soon is not None and wait_to_day_start <= 0.96 and not soon:
            return idle_low, idle_high, now, False, c_lo_real, c_hi_real

        wait = wait_to_day_start + max(0.0, self.expected_arrival_hour - self.day_start)
        pre_target_low = comfort_low
        lead = self._compute_jit_lead_hours(estimate, pre_target_low, comfort_high, mass_now, z_outside, max_flow)
        if lead > 0.0 and wait <= lead:
            self.precond_ran_today = True
            steps_left = max(1.0, wait * 12.0 - 2.5)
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
            zero_chill_low_p = (p <= 250.0) & (np.maximum(mixed - supply[:, 0], 0.0) <= 1e-4)
            if self.precool_target_shift > 0.05:
                hi_pc = np.where(
                    zero_chill_low_p[:, None] & active_group[None, :],
                    np.maximum(lo + 0.65, hi - self.precool_target_shift),
                    hi,
                )
                nh_pc = (hi_pc - temp[None, :]) / gain[None, :] + tie[None, :] * hi_pc - pull[None, :]
            else:
                hi_pc = hi
                nh_pc = nh

            cool = least * (supply - hi_pc) > nh_pc
            if self.enable_gen_fix:
                # Module #3: Exact heat-balance damper sizing down to `hi - 0.08`, eliminating pointless full-open fan spikes when `supply >= hi - 0.08`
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
            zero_chill_low_p = np.zeros(p.shape[0], dtype=bool)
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

        # Module #2: Free-economizer (`chiller == 0`, `p <= 250 Pa`) pre-cooling credit ONLY when zero real comfort miss!
        if mode != 1 and self.precool_target_shift > 0.05 and self.precool_active_bonus > 0.0:
            safe_econ = zero_chill_low_p & (np.max(miss, axis=1) <= 0.01)
            if np.any(safe_econ):
                hi_floor = np.maximum(lo + 0.65, hi - self.precool_target_shift)
                stored_k = np.clip(hi - np.maximum(after, hi_floor), 0.0, self.precool_target_shift)
                z_cap_weight = np.where(active_group, self.area[self._cur_group] * self.precool_active_bonus, 0.0)
                cost = cost - np.where(safe_econ, stored_k @ z_cap_weight, 0.0)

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
        active_group,
        mode=0,
    ):
        if mode == 1:
            r_vals = np.array([self.RECIRCULATION_CAP, 0.0]) if outside > back + 0.2 else np.array([self.RECIRCULATION_CAP])
            gp, gs, gr = np.meshgrid(np.clip(self.PRESSURES, self.PRESSURE_FLOOR, self.pst_max), np.array([self.sat_max]), r_vals, indexing="ij")
            gp, gs, gr = gp.ravel(), gs.ravel(), gr.ravel()
        else:
            gp, gs, gr = self.grid_p, self.grid_s, self.grid_r

        c_best, c_cost, c_full, c_cond, c_sup, c_coil, c_miss, c_chill, c_after = self._eval_grid_mode(
            gp, gs, gr,
            temp, low, high, gain, tie, pull, need_low, need_high,
            back, outside, water, max_flow, elec_weight, w_comfort_group, active_group, mode=mode,
        )
        p0, s0, r0 = float(gp[c_best]), float(gs[c_best]), float(gr[c_best])

        p_fine = np.unique(np.clip(p0 * self.FINE_P_SCALES, self.PRESSURE_FLOOR, self.pst_max))
        if mode == 1:
            s_fine = np.array([self.sat_max])
            r_fine = np.array([r0])
        else:
            s_fine = np.unique(np.clip(s0 + self.FINE_S_OFFSETS, self.sat_min, self.sat_max))
            r_fine = np.unique(np.clip(r0 + self.FINE_R_OFFSETS, 0.0, self.RECIRCULATION_CAP))
        fp, fs, fr = np.meshgrid(p_fine, s_fine, r_fine, indexing="ij")
        fp, fs, fr = fp.ravel(), fs.ravel(), fr.ravel()

        f_best, f_cost, f_full, f_cond, f_sup, f_coil, f_miss, f_chill, f_after = self._eval_grid_mode(
            fp, fs, fr,
            temp, low, high, gain, tie, pull, need_low, need_high,
            back, outside, water, max_flow, elec_weight, w_comfort_group, active_group, mode=mode,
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

    def _night_flush_plan(self, group, temp, load, mass, outside, max_flow, hour, day, now, soon, c_lo_real, c_hi_real):
        """Calibrated Selective Night Flush with exact RC anti-overcooling guard."""
        if now or not (1.25 <= hour <= 5.25):
            return None
        wait = self._hours_to_start(hour, day)
        if not (0.65 <= wait <= 4.8):
            return None
        if soon is not None and wait <= 0.96 and not soon:
            return None

        min_cool_ewma = max(1200.0, 25.0 * float(self.nz))
        if self.recent_cool_ewma < min_cool_ewma or self.recent_cool_ewma < 2.2 * self.recent_heat_ewma:
            return None

        mean_mass = float(np.mean(mass))
        mean_temp = float(np.mean(temp))
        if mean_mass <= c_hi_real - 0.95 or mean_temp <= c_hi_real - 1.10:
            return None
        if outside >= mean_mass - 4.5 or outside >= mean_temp - 4.5 or outside < 283.0:
            return None
        if float(np.min(temp)) <= c_lo_real + 1.35:
            return None

        want_flush = (temp > c_hi_real - 0.90) & (mass > c_hi_real - 0.90) & (temp > outside + 4.5)
        if int(np.sum(want_flush)) < max(1, (group.size + 1) // 2):
            return None

        damper = np.where(want_flush, 1.0, self.DAMPER_FLOOR)
        full_200 = self.AIR_WK * max_flow * math.sqrt(self.PRESSURE_FLOOR / self.DESIGN_PRESSURE)
        cond = damper * full_200

        gain = self.gain[group]
        ua_g = self.ua[group] if self.enable_pump_boiler_u else 0.0
        tie = self.coupling[group] + ua_g
        pull = load + self.coupling[group] * mass + ua_g * outside
        after_nf = (temp + gain * (cond * outside + pull)) / (1.0 + gain * (cond + tie))
        if float(np.min(after_nf)) <= c_lo_real + 1.25:
            return None

        # Bounded exponential RC relaxation check toward thermal mass (avoids false multi-hour linear overcool block!)
        floating_nf = (after_nf + gain * pull) / (1.0 + gain * tie)
        drift_per_step = np.minimum(0.0, floating_nf - after_nf)
        eff_steps = min(8.0, max(1.0, (wait - self.STEP_HOURS) * 12.0))
        proj_morning = after_nf + eff_steps * drift_per_step
        if float(np.min(proj_morning)) <= c_lo_real + 0.85:
            return None

        self.stats["night_flush_ahu_steps"] += 1
        return {
            "run": 1,
            "pressure": self.PRESSURE_FLOOR,
            "setpoint": self.sat_max,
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
        c_lo_real,
        c_hi_real,
        count,
    ):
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

        # Account for pre-cooling opportunity cost when comparing AHU OFF vs ON during pre-cool window
        gone_group = ((self.released | self.single_zone_released)[group]) if self.enable_occ_gating else self.released[group]
        active_group = (~gone_group) if now else np.ones(group.size, dtype=bool)
        can_precool_from_off = False
        if (
            self.precool_target_shift > 0.05
            and self.precool_active_bonus > 0.0
            and np.any(active_group)
            and outside <= c_hi_real - 5.0
            and float(np.mean(floating[active_group])) >= c_hi_real - 0.45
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

        # Heat-Conserving Mode Separation with Post-Step Real-Band Safety Guard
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

        # AHU-OFF gating vs occupancy-weighted anti-neglect guard
        if cost_off <= best_cost:
            if now and np.any(active_group):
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

        # Zero-OA-Tax Floor Micro Co-Heating in cold weather (`back - outside >= 14 K`, Heating Mode)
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

    def _optimize_shared_pump_pressure(
        self,
        want,
        active_heat,
        water,
        supply,
        conductance,
        estimate,
        low,
        high,
        load,
        mass_now,
        z_outside,
        outside_mean,
        elec_weight,
        w_comfort,
    ):
        """Module #5: Coordinate building-wide shared pump head across all K AHUs."""
        p_max = float(np.clip(np.max(want) ** 2 * self.PUMP_SAFETY, 0.0, self.dp_max))
        if not self.enable_pump_boiler_u or outside_mean < 265.0 or p_max <= 4.8 or int(np.sum(active_heat)) <= 1:
            return p_max

        # Evaluate 12 candidate pressures from 2.5 bar up to p_max against exact building-wide objective
        p_low = min(2.5, 0.35 * p_max)
        p_cands = np.unique(np.concatenate([
            np.linspace(p_low, p_max, 11),
            np.array([min(self.DESIGN_PUMP_BAR, p_max), p_max]),
        ]))
        sqrt_p = np.sqrt(np.maximum(p_cands, 1e-6))[:, None]  # (M, 1)
        valves_m = np.where(active_heat[None, :], np.clip(want[None, :] / sqrt_p, 0.0, 1.0), 0.0)

        # Exact simulator pump power: P_pump = PUMP_W_COEFF * p^1.5 * sum(valve_z)
        pump_w = self.PUMP_W_COEFF * (p_cands ** 1.5) * np.sum(valves_m, axis=1)

        max_air_h = conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0)
        lift_w = np.maximum(water - supply, 0.0)
        deliv_m = np.minimum(
            self.COIL_WK * sqrt_p * valves_m * lift_w[None, :],
            max_air_h[None, :],
        )

        tie_all = self.coupling + self.ua
        pull_all = load + self.coupling * mass_now + self.ua * z_outside
        after_m = (estimate[None, :] + self.gain[None, :] * (deliv_m + (conductance * supply + pull_all)[None, :])) / (
            1.0 + self.gain[None, :] * (conductance + tie_all)[None, :]
        )
        miss_m = np.maximum(low[None, :] - after_m, 0.0) + np.maximum(after_m - high[None, :], 0.0)
        miss_eff_m = np.where(miss_m <= 5.0, miss_m, 5.0 + 0.2 * (miss_m - 5.0) ** 2)

        tot_obj = elec_weight * pump_w + np.sum(deliv_m, axis=1) + (miss_eff_m @ w_comfort)
        best_idx = int(np.argmin(tot_obj))
        p_chosen = float(p_cands[best_idx])
        if p_chosen < p_max - 0.5:
            self.stats["pump_coordinated_steps"] += 1
        return p_chosen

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
        if np.any(active_heat):
            pressure = self._optimize_shared_pump_pressure(
                want, active_heat, water, supply, conductance,
                estimate, low, high, load, mass_now, z_outside, outside_mean, elec_weight, w_comfort,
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

        # Smart Energy-Aware Boiler Setpoint Control + Universal End-of-Day Tank Harvest (Module #5)
        if self.water_slot:
            eff_end = self.day_end - self.STEP_HOURS
            hours_rem = max(0.0, eff_end - hour) if now else 0.0
            if self.heat_clock == 0:
                total_coil_kw = float(np.sum(delivered)) / 1000.0
                if self.enable_pump_boiler_u:
                    # Universal cold/mild tank harvest: coast down safely to `coast_req_water` at `COAST_PUMP_BAR`
                    c_pad = 1.6 if outside_mean < 265.0 else 0.7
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

    def experiment_diagnostics(self):
        return {
            **{"v4_" + key: value for key, value in self.stats.items()},
            "occ_norm_locked": self.occ_norm_locked,
            "occ_norm_c": self.occ_norm_c,
            "mean_ua_w_per_m2k": float(np.mean(self.ua / np.maximum(self.area, 1.0))),
            "occupancy_signature": float(np.median(self.samples)) if self.samples else 0.0,
            "occupancy_capacity": self._capacity(),
            "expected_arrival_hour": self.expected_arrival_hour,
            "lead_scale": self.lead_scale,
        }
