import base64
import io
import os
import numpy as np
from my_policy import OptimizedHeatBalancePolicy

# Dán toàn bộ nội dung file mlp_weights_b64.txt (8.840 ký tự) vào đây
# để chạy trên Kaggle Notebook 100% offline mà không cần file trọng số rời.
EMBEDDED_WEIGHTS_B64 = "UEsDBC0AAAAAAAAAIQC//yur//////////8KABQAeF9tZWFuLm5weQEAEAC4AAAAAAAAALgAAAAAAAAAk05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDE0LCksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAqZNuU97EN1O8fJvr74oXK55C3+tt1dWLyCsl09pC3CPvOSlD4boi890vHFvRSis7cpgoq80TK6PFBLAwQtAAAAAAAAACEAV5EP2f//////////CQAUAHhfc3RkLm5weQEAEAC4AAAAAAAAALgAAAAAAAAAk05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKDE0LCksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAr//UA/fm+lPjg5Pz/H/zQ/eQo1P0QWMD/ZpDs/SF4BP1yz+z6ITWM+Ch8+PrsoPTw6+oo+JIbiPlBLAwQtAAAAAAAAACEAAWBDBv//////////CgAUAHlfbWVhbi5ucHkBABAAhAAAAAAAAACEAAAAAAAAAJNOVU1QWQEAdgB7J2Rlc2NyJzogJzxmNCcsICdmb3J0cmFuX29yZGVyJzogRmFsc2UsICdzaGFwZSc6ICgpLCB9ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAKHBu7ulBLAwQtAAAAAAAAACEAIFyfrf//////////CQAUAHlfc3RkLm5weQEAEACEAAAAAAAAAIQAAAAAAAAAk05VTVBZAQB2AHsnZGVzY3InOiAnPGY0JywgJ2ZvcnRyYW5fb3JkZXInOiBGYWxzZSwgJ3NoYXBlJzogKCksIH0gICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgIAoAAIA/UEsDBC0AAAAAAAAAIQA6vBNL//////////8GABQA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"


class HybridHeatBalancePolicy(OptimizedHeatBalancePolicy):
    """Kết hợp mô hình cân bằng nhiệt vật lý với mạng Residual MLP đã huấn luyện."""

    name = "hybrid_heat_balance_dispatch"
    RESIDUAL_SCALE = 1.0  # Hệ số điều tiết độ lớn phần bù trong khoảng [0.0, 1.0]

    def __init__(self, building_meta_data, action_spec=None):
        self._load_mlp_weights()
        super().__init__(building_meta_data, action_spec)

    def _load_mlp_weights(self):
        if EMBEDDED_WEIGHTS_B64.strip():
            raw = base64.b64decode(EMBEDDED_WEIGHTS_B64.strip())
            data = np.load(io.BytesIO(raw))
        else:
            here = os.path.dirname(os.path.abspath(__file__))
            candidates = [
                "residual_mlp_weights.npz",
                os.path.join(here, "residual_mlp_weights.npz"),
                os.path.join(here, "..", "residual_mlp_weights.npz"),
            ]
            weight_path = next((p for p in candidates if os.path.exists(p)), None)
            if weight_path is None:
                raise FileNotFoundError(
                    "Không tìm thấy 'residual_mlp_weights.npz' và chưa khai báo EMBEDDED_WEIGHTS_B64."
                )
            data = np.load(weight_path)

        self.x_mean = data["x_mean"].astype(np.float32)
        self.x_std = data["x_std"].astype(np.float32)
        self.y_mean = float(data["y_mean"])
        self.y_std = float(data["y_std"])
        self.W1 = data["W1"].astype(np.float32)
        self.b1 = data["b1"].astype(np.float32)
        self.W2 = data["W2"].astype(np.float32)
        self.b2 = data["b2"].astype(np.float32)
        self.W3 = data["W3"].astype(np.float32)
        self.b3 = data["b3"].astype(np.float32)

    def reset(self):
        super().reset()
        self._last_raw_error = np.zeros(self.nz, dtype=np.float32)
        self._last_delta_q = np.zeros(self.nz, dtype=np.float64)

    def _extract_zone_features(self, obs, reading, hour, day):
        t_mid = 0.5 * (self.comfort[0] + self.comfort[1])
        mass_ref = self.mass if self.mass is not None else reading

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        t_out = outside[self.zone_ahu] if self.na > 0 else np.full(self.nz, 290.0)

        now_flag = (
            float(obs[self.now_col] > 0.5)
            if self.now_col is not None
            else float(self.day_start <= hour < self.day_end)
        )
        count = (
            float(obs[self.count_col])
            if (self.count_col is not None and np.isfinite(obs[self.count_col]))
            else 0.0
        )
        occ_density = np.clip(count / max(float(self.area.sum()), 1.0) * 100.0, 0.0, 5.0)

        hod_rad = hour * np.pi / 12.0
        dow_rad = (day if day is not None else 2) * 2.0 * np.pi / 7.0

        if self.applied:
            cond_prev, sup_prev, coil_prev, _, _ = self.applied[-1]
            coil_wm2 = coil_prev / self.area
            vent_wm2 = cond_prev * (sup_prev - reading) / self.area
        else:
            coil_wm2 = np.zeros(self.nz)
            vent_wm2 = np.zeros(self.nz)

        return np.column_stack([
            (reading - t_mid) / 5.0,
            (reading - mass_ref) / 3.0,
            (t_out - reading) / 15.0,
            np.full(self.nz, np.sin(hod_rad)),
            np.full(self.nz, np.cos(hod_rad)),
            np.full(self.nz, np.sin(dow_rad)),
            np.full(self.nz, np.cos(dow_rad)),
            np.full(self.nz, now_flag),
            np.full(self.nz, occ_density),
            np.clip(coil_wm2 / 50.0, -2.0, 2.0),
            np.clip(vent_wm2 / 50.0, -2.0, 2.0),
            np.clip(self._last_raw_error / 2.0, -1.5, 1.5),
            np.clip((self.load / self.area) / 30.0, -2.0, 2.0),
            np.log(np.maximum(self.area, 4.0) / 100.0),
        ]).astype(np.float32)

    def _predict_residual_watts(self, X_feat):
        x_norm = (X_feat - self.x_mean) / self.x_std
        h1 = np.tanh(x_norm @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        y_norm = (h2 @ self.W3 + self.b3).reshape(-1)
        q_res_wm2 = np.clip(y_norm * self.y_std + self.y_mean, -45.0, 45.0)
        return self.RESIDUAL_SCALE * q_res_wm2.astype(np.float64) * self.area

    def _decide(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs)
        hour, day = self._clock(obs)

        # Cập nhật _last_raw_error trước _observe() để khớp hoàn toàn với lúc thu thập dữ liệu
        if self.seen is not None and len(self.applied) >= 2:
            record = self.applied[-2]
            predicted = self._step_model(self.seen, record, self._mode_load(record[3]))
            self._last_raw_error = np.clip(reading - predicted, -3.0, 3.0).astype(np.float32)

        X_feat = self._extract_zone_features(obs, reading, hour, day)
        delta_q_res = self._predict_residual_watts(X_feat)

        self._observe(reading)
        try:
            self._sense(obs)
        except Exception:
            self.sense_dead = True
            self.released[:] = False

        now_flag = bool(obs[self.now_col] > 0.5) if self.now_col is not None else True
        estimate = reading
        if self.applied:
            prev_load = self._mode_load(self.applied[-1][3]) + self._last_delta_q
            estimate = self._step_model(reading, self.applied[-1], prev_load)
            estimate = np.clip(estimate, reading - 6.0, reading + 6.0)

        mass_now = self.mass + self.MASS_RATE * (estimate - self.mass)
        low, high, now, engaged = self._targets(obs, estimate, hour, day)
        load = self._mode_load(now_flag) + delta_q_res
        self._last_delta_q = delta_q_res
        self.debug = (estimate.copy(), low.copy(), high.copy(), reading.copy())

        outside = np.array([
            self._kelvin(obs[c], "outside_air_temperature_sensor", 290.0) if c is not None else 290.0
            for c in self.outside_col
        ])
        water = (
            self._kelvin(obs[self.water_col], "supply_water_temperature_sensor", 330.0)
            if self.water_col is not None
            else 330.0
        )
        max_flow = np.full(self.nz, 2.0)
        known = self.flow_col >= 0
        if np.any(known):
            listed = obs[self.flow_col[known]]
            max_flow[known] = np.where(np.isfinite(listed) & (listed > 0.01) & (listed < 100.0), listed, 2.0)

        continuous = np.full(self.n_continuous, -1.0, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        conductance = np.zeros(self.nz)
        supply = np.full(self.nz, 290.0)
        coil = np.zeros(self.nz)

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
            )
            discrete[a] = plan["run"]
            self.stats["ahu_on_steps" if plan["run"] else "ahu_off_steps"] += 1
            self.stats["shortfall_k"] += plan["miss"]
            name = self.ahus[a]
            continuous[self.sat_slot[a]] = self._encode(
                f"{name}_supply_air_temperature_setpoint", plan["setpoint"], 285.0, 305.0
            )
            continuous[self.pressure_slot[a]] = self._encode(
                f"{name}_supply_air_static_pressure_setpoint", plan["pressure"], 0.0, 2000.0
            )
            continuous[self.recirc_slot[a]] = self._encode(
                f"{name}_recirculation_percentage_command", plan["recirc"], 0.0, 1.0
            )
            continuous[self.damper_slot[group]] = self._encode(
                "supply_air_damper_percentage_command", plan["damper"], 0.0, 1.0
            )
            conductance[group] = plan["conductance"]
            supply[group] = plan["supply"]
            coil[group] = plan["coil"]

        active_heat = coil > self.COIL_DEADBAND_W
        lift = np.maximum(water - supply, 1.0)
        want = np.where(active_heat, coil / (self.COIL_WK * lift), 0.0)
        pressure = float(np.clip(np.max(want) ** 2 * self.PUMP_SAFETY, 0.0, 20.0)) if np.any(active_heat) else 0.0
        if pressure > 0.0:
            valve = np.clip(want / np.sqrt(pressure), 0.0, 1.0)
            discrete[-1] = 1
            self.heat_clock = 0
        else:
            valve = np.zeros(self.nz)
            self.heat_clock += 1

        delivered = np.minimum(
            self.COIL_WK * np.sqrt(pressure) * valve * np.maximum(water - supply, 0.0),
            conductance * np.maximum(self.DISCHARGE_LIMIT - supply, 0.0),
        )
        continuous[self.valve_slot] = self._encode("reheat_valve_percentage_command", valve, 0.0, 1.0)

        if self.water_slot:
            if self.heat_clock == 0:
                req_water = float(np.max(np.where(
                    active_heat,
                    supply + coil / (self.COIL_WK * np.sqrt(self.TARGET_PUMP_BAR)),
                    self.HOT_WATER_MIN,
                )))
                if pressure > 8.0:
                    self.boost_until = self.k + 24
                if self.k < self.boost_until:
                    req_water = max(req_water, self.HOT_WATER_BOOST)
                req_water = float(np.clip(req_water, self.HOT_WATER_MIN, self.HOT_WATER_BOOST))
                self.water_target = max(req_water, 0.85 * self.water_target + 0.15 * req_water)
            elif self.heat_clock < self.WATER_IDLE_STEPS:
                self.water_target = max(self.HOT_WATER_IDLE, 0.88 * self.water_target + 0.12 * self.HOT_WATER_IDLE)
            else:
                self.water_target = self.HOT_WATER_IDLE
            continuous[self.water_slot[0]] = self._encode(
                "supply_water_temperature_setpoint", self.water_target, 310.0, 350.0
            )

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