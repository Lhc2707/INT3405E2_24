"""Exact 2-Step Bellman Duty-Cycling (PWM) Breakthrough HVAC Control Policy (V3).

Inherits directly from `BreakthroughPhysicsPolicy` (`my_policy_v2.py`) without
modifying `my_policy.py` or `my_policy_v2.py`.

V3 Structural Upgrade — Exact 2-Step Analytical Bellman Pulse-vs-Continuous Test:
1. For each AHU `a` during occupied comfort hours, compute the exact 1-step
   continuous dispatch (`Plan A`, cost = `cost_1`) on real comfort targets
   `(low, high)` (keeping `AHU = OFF` whenever `cost_off <= cost_1`).
2. Whenever `Plan A` must turn ON (`run = 1`) and enough workday remains,
   analytically invert the zone RC model with `AHU = OFF` (`conductance = 0,
   coil = 0`) to find the EXACT minimum end-of-step-`k` temperatures
   `(low_2step, high_2step)` required so that ALL active zones on AHU `a`
   survive step `k+1` with `AHU = OFF` (`run_command = 0`):
       T_req_lo = (1 + gain * tie) * low  - gain * pull
       T_req_hi = (1 + gain * tie) * high - gain * pull
   Only zones that would actually drift past `[low, high]` at step `k+1` request
   a buffer; already-comfortable zones request zero extra conditioning.
3. Evaluate `Plan B` (1-step pulse at step `k` targeting `(low_2step, high_2step)`
   followed by full COAST `run_command = 0` at step `k+1`). Accept `Plan B`
   ONLY when:
   - `Plan B` leaves negligible comfort shortfall (`miss_B <= 0.08 K`), AND
   - `cost_B < PWM_ACCEPT_RATIO * cost_1` (strictly cheaper than 2 continuous
     steps `2 * cost_1`, automatically rejecting any pulse that would spike
     static pressure `P_st` or trigger mechanical chiller unnecessarily!).
4. Safe Mode-Separated Pulsing: avoids Simultaneous Cooling & Reheat on mild
   cross-load steps while falling back to mixed dispatch if both sides violate.
"""

import math
import numpy as np

from my_policy_v2 import BreakthroughPhysicsPolicy


class PulseWidthBreakthroughPolicy(BreakthroughPhysicsPolicy):
    name = "pulse_width_breakthrough_v3"

    PWM_ENABLED = True
    PWM_ACCEPT_RATIO_COOL = 1.72     # Accept 2-step free-economizer cool pulse if cost_B < 1.72 * cost_1
    PWM_ACCEPT_RATIO_HEAT = 1.55     # Accept 2-step heat pulse only if strictly cheaper with no P_st spike
    PWM_MAX_PULSE_MISS_K = 0.05      # Only accept Plan B if all zones truly clear step k+1 coasting
    PWM_MAX_SHIFT_K = 0.55           # Safety cap on 1-step analytical buffer [K]
    PWM_MIN_REM_HOURS = 0.35         # Disable 2-step pulsing in final 21 min before day_end
    PWM_HEAT_MICRO_K = 0.18          # Fallback zero-OA-tax floor co-heat [K] when 2-step pulse not feasible
    PWM_HEAT_MIN_OA_DELTA_K = 14.0   # Only floor co-heat when (back - outside) >= 14 K
    PWM_HEAT_MAX_BAR = 5.5
    PWM_TAPER_HOURS = 0.75
    PWM_OPPOSITE_CRITICAL_K = 0.05   # Allow mixed dispatch if opposite side violates > 0.05 K

    def reset(self):
        super().reset()
        self.stats["pwm_2step_accepted"] = 0
        self.stats["pwm_2step_rejected"] = 0
        self.stats["pwm_coast_steps"] = 0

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
        mixed = r * back + (1.0 - r) * outside
        supply = mixed[:, None] if mode == 1 else np.minimum(s, mixed)[:, None]

        full = self.AIR_WK * max_flow[None, :] * np.sqrt(p / self.DESIGN_PRESSURE)[:, None]
        least = self.DAMPER_FLOOR * full
        hot = min(self.DISCHARGE_LIMIT, water)
        lo, hi = low[None, :], high[None, :]
        nl, nh = need_low[None, :], need_high[None, :]

        if mode != -1:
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
        coil = np.where(heat, coil, 0.0)
        after = (temp[None, :] + gain[None, :] * (coil + conductance * supply + pull[None, :])) / (
            1.0 + gain[None, :] * (conductance + tie[None, :])
        )
        miss = np.maximum(lo - after, 0.0) + np.maximum(after - hi, 0.0)
        miss_eff = np.where(miss <= 5.0, miss, 5.0 + 0.2 * (miss - 5.0) ** 2)

        air = conductance.sum(axis=1)
        fan = air / self.AIR_WK * np.maximum(p, self.PRESSURE_FLOOR) / self.FAN_EFFICIENCY * (2.0 - r)
        chiller = np.zeros_like(fan) if mode == 1 else (air * np.maximum(mixed - supply[:, 0], 0.0) / self.COOLING_COP)
        lift_c = np.maximum(water - supply, 1.0)
        want_c = coil / (self.COIL_WK * lift_c)
        p_req = np.clip(np.max(want_c, axis=1) ** 2, 0.0, 20.0)
        pump = self.PUMP_W_COEFF * p_req * np.sum(want_c, axis=1)

        comfort_cost = miss_eff @ w_comfort_group
        cost = elec_weight * (fan + chiller + pump) + coil.sum(axis=1) + comfort_cost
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
        )

    def _search_coarse_fine(
        self,
        temp,
        low,
        high,
        gain,
        tie,
        pull,
        back,
        outside,
        water,
        max_flow,
        elec_weight,
        w_comfort_group,
        mode=0,
    ):
        need_low = (low - temp) / gain + tie * low - pull
        need_high = (high - temp) / gain + tie * high - pull

        if mode == 1:
            r_vals = np.array([self.RECIRCULATION_CAP, 0.0]) if outside > back + 0.2 else np.array([self.RECIRCULATION_CAP])
            gp, gs, gr = np.meshgrid(self.PRESSURES, np.array([305.0]), r_vals, indexing="ij")
            gp, gs, gr = gp.ravel(), gs.ravel(), gr.ravel()
        else:
            gp, gs, gr = self.grid_p, self.grid_s, self.grid_r

        c_best, c_cost, c_full, c_cond, c_sup, c_coil, c_miss, c_chill = self._eval_grid_mode(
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

        f_best, f_cost, f_full, f_cond, f_sup, f_coil, f_miss, f_chill = self._eval_grid_mode(
            fp, fs, fr,
            temp, low, high, gain, tie, pull, need_low, need_high,
            back, outside, water, max_flow, elec_weight, w_comfort_group, mode=mode,
        )

        if f_cost < c_cost:
            return (
                f_cost, float(fp[f_best]), float(fs[f_best]), float(fr[f_best]),
                f_full, f_cond, f_sup, f_coil, f_miss, f_chill,
            )
        return (
            c_cost, p0, s0, r0,
            c_full, c_cond, c_sup, c_coil, c_miss, c_chill,
        )

    def _dispatch_pwm(
        self,
        a,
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
    ):
        if not self.PWM_ENABLED or not engaged or not now:
            return self._dispatch(
                group, temp, low, high, load, mass, outside, water, max_flow,
                engaged, elec_weight, w_comfort_group, hour, day, now,
            )

        gain = self.gain[group]
        tie = self.coupling[group]
        pull = load + tie * mass
        floating = (temp + gain * pull) / (1.0 + gain * tie)

        miss_lo_off = np.maximum(low - floating, 0.0)
        miss_hi_off = np.maximum(floating - high, 0.0)
        miss_lo_eff = np.where(miss_lo_off <= 5.0, miss_lo_off, 5.0 + 0.2 * (miss_lo_off - 5.0) ** 2)
        miss_hi_eff = np.where(miss_hi_off <= 5.0, miss_hi_off, 5.0 + 0.2 * (miss_hi_off - 5.0) ** 2)
        cost_off_heat = float(np.dot(miss_lo_eff, w_comfort_group))
        cost_off_cool = float(np.dot(miss_hi_eff, w_comfort_group))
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
            "miss": float((miss_lo_off + miss_hi_off).sum()),
            "chiller_w": 0.0,
        }

        if cost_off <= 0.0:
            self.stats["pwm_coast_steps"] += 1
            return off

        weights = self.last_flow[group]
        back = float(np.sum(weights * temp) / max(np.sum(weights), 1e-9))

        # Safe mode-separated pulsing
        max_lo = float(np.max(miss_lo_off))
        max_hi = float(np.max(miss_hi_off))
        if max_lo > self.PWM_OPPOSITE_CRITICAL_K and max_hi > self.PWM_OPPOSITE_CRITICAL_K:
            chosen_mode = 0
        elif cost_off_heat >= cost_off_cool:
            chosen_mode = 1
        else:
            chosen_mode = -1

        # Plan A: Exact 1-step continuous dispatch on real comfort targets (low, high)
        plan_a = self._search_coarse_fine(
            temp, low, high, gain, tie, pull, back, outside, water,
            max_flow, elec_weight, w_comfort_group, mode=chosen_mode,
        )
        cost_1 = plan_a[0]
        if cost_off <= cost_1:
            self.stats["pwm_coast_steps"] += 1
            return off

        best = plan_a
        accepted_2step = False

        # Plan B: Exact 2-Step Analytical Bellman Pulse-vs-Continuous Test
        # Invert RC dynamics with AHU=OFF to find exact end-of-step-k targets so ALL active zones coast OFF at k+1!
        rem = max(0.0, self.day_end - hour)
        active_group = ~self.released[group]
        if rem > self.PWM_MIN_REM_HOURS and chosen_mode != 0:
            t_req_lo = (1.0 + gain * tie) * low - gain * pull
            t_req_hi = (1.0 + gain * tie) * high - gain * pull

            low_b = low.copy()
            high_b = high.copy()
            all_clearable = False
            if chosen_mode == 1:
                req_lo_capped = np.clip(t_req_lo, low, np.minimum(high - 0.35, low + self.PWM_MAX_SHIFT_K))
                low_b = np.where(active_group & (t_req_lo > low + 0.01), req_lo_capped, low)
                # Require NO active zone to be clipped — otherwise step k+1 will NOT turn OFF!
                all_clearable = bool(
                    np.any(low_b > low + 0.01)
                    and np.all(t_req_lo[active_group] <= low_b[active_group] + 0.015)
                )
            elif plan_a[9] <= 10.0 and plan_a[1] <= 220.0:
                # In COOL mode, ONLY pulse under FREE ECONOMIZER (chiller == 0, low P_st) — never inflate chiller!
                req_hi_capped = np.clip(t_req_hi, np.maximum(low + 0.35, high - self.PWM_MAX_SHIFT_K), high)
                high_b = np.where(active_group & (t_req_hi < high - 0.01), req_hi_capped, high)
                all_clearable = bool(
                    np.any(high_b < high - 0.01)
                    and np.all(t_req_hi[active_group] >= high_b[active_group] - 0.015)
                )

            if all_clearable:
                plan_b = self._search_coarse_fine(
                    temp, low_b, high_b, gain, tie, pull, back, outside, water,
                    max_flow, elec_weight, w_comfort_group, mode=chosen_mode,
                )
                cost_b, p_b, miss_b, chill_b = plan_b[0], plan_b[1], plan_b[8], plan_b[9]
                ratio = self.PWM_ACCEPT_RATIO_HEAT if chosen_mode == 1 else self.PWM_ACCEPT_RATIO_COOL
                no_p_spike = p_b <= plan_a[1] + 10.0
                no_chill_spike = (chosen_mode == 1) or (chill_b <= 10.0)
                if miss_b <= self.PWM_MAX_PULSE_MISS_K and no_p_spike and no_chill_spike and cost_b < ratio * cost_1:
                    best = plan_b
                    accepted_2step = True
                    self.stats["pwm_2step_accepted"] += 1
                else:
                    self.stats["pwm_2step_rejected"] += 1

        (
            best_cost, best_p, best_s, best_r,
            best_full, best_cond, best_sup, best_coil, best_miss, best_chill,
        ) = best

        # Fallback Zero-OA-Tax Floor Micro Co-Heating when 2-step heat pulse wasn't feasible (heavy cold weather)
        taper = float(np.clip((rem - 0.15) / max(self.PWM_TAPER_HOURS, 1e-6), 0.0, 1.0))
        if (
            not accepted_2step
            and taper > 0.05
            and chosen_mode == 1
            and (back - outside) >= self.PWM_HEAT_MIN_OA_DELTA_K
            and water > best_sup + 2.0
        ):
            charge_h = self.PWM_HEAT_MICRO_K * taper
            target_h = np.minimum(high - 0.50, low + charge_h)
            cooling_drift = floating < (temp - 0.005)
            cand = active_group & cooling_drift & (floating < target_h)
            if np.any(cand):
                hot = min(self.DISCHARGE_LIMIT, water)
                discharge_cap = best_cond * np.maximum(hot - best_sup, 0.0)
                lift_w = max(water - best_sup, 1.0)
                cur_want = float(np.max(best_coil / (self.COIL_WK * lift_w))) if np.any(best_coil > 0.0) else 0.0
                bar_cap = max(self.PWM_HEAT_MAX_BAR, cur_want * cur_want)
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
            plan = self._dispatch_pwm(
                a,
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

        if now:
            self.recent_cool_ewma = 0.992 * self.recent_cool_ewma + 0.008 * (total_chiller_w * self.COOLING_COP)
            self.recent_heat_ewma = 0.992 * self.recent_heat_ewma + 0.008 * float(np.sum(delivered))

        if self.water_slot:
            hours_rem = max(0.0, self.day_end - hour) if now else 0.0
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
            elif self.heat_clock < self.WATER_IDLE_STEPS and now and hours_rem > 0.55:
                self.water_target = max(self.HOT_WATER_IDLE, 0.88 * self.water_target + 0.12 * self.HOT_WATER_IDLE)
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
