import weakref
import numpy as np
from my_policy import OptimizedHeatBalancePolicy


class ResidualCollectorPolicy(OptimizedHeatBalancePolicy):
    """Chạy điều khiển vật lý gốc và tự động gom mẫu (đặc trưng vùng, tải nhiệt dư W/m2)."""

    GLOBAL_X = []
    GLOBAL_Y = []
    _INSTANCES = weakref.WeakSet()

    def __init__(self, building_meta_data, action_spec=None):
        super().__init__(building_meta_data, action_spec)
        ResidualCollectorPolicy._INSTANCES.add(self)

    def reset(self):
        if getattr(self, "X_buf", None):
            ResidualCollectorPolicy._flush_buffers(self.X_buf, self.y_buf)
        super().reset()
        self.X_buf = []
        self.y_buf = []
        self._pending_features = {}
        self._last_raw_error = np.zeros(self.nz, dtype=np.float32)

    def __del__(self):
        try:
            if getattr(self, "X_buf", None):
                ResidualCollectorPolicy._flush_buffers(self.X_buf, self.y_buf)
                self.X_buf = []
                self.y_buf = []
        except Exception:
            pass

    @classmethod
    def _flush_buffers(cls, x_list, y_list):
        if x_list:
            cls.GLOBAL_X.append(np.concatenate(x_list, axis=0))
            cls.GLOBAL_Y.append(np.concatenate(y_list, axis=0))

    @classmethod
    def save_global(cls, out_path: str):
        for inst in list(cls._INSTANCES):
            if inst.X_buf:
                cls._flush_buffers(inst.X_buf, inst.y_buf)
                inst.X_buf = []
                inst.y_buf = []
        if not cls.GLOBAL_X:
            raise RuntimeError("Chưa thu thập được mẫu nào. Kiểm tra lại việc chạy mô phỏng.")
        X = np.concatenate(cls.GLOBAL_X, axis=0)
        y = np.concatenate(cls.GLOBAL_Y, axis=0)
        np.savez_compressed(out_path, X=X, y=y)
        print(f"Saved {X.shape[0]} zone-step samples -> {out_path}")
        cls.GLOBAL_X.clear()
        cls.GLOBAL_Y.clear()

    def extract_zone_features(self, obs, reading, hour, day):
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

    def _decide(self, obs):
        obs_arr = np.asarray(obs, dtype=float).reshape(-1)
        reading = self._zone_temperatures(obs_arr)
        hour, day = self._clock(obs_arr)

        if self.seen is not None and len(self.applied) >= 2 and (self.k - 2) in self._pending_features:
            record = self.applied[-2]
            predicted = self._step_model(self.seen, record, self._mode_load(record[3]))
            raw_error = np.clip(reading - predicted, -3.0, 3.0)
            self._last_raw_error = raw_error.astype(np.float32)

            stiffness = (1.0 + self.gain * (record[0] + self.coupling)) / self.gain
            q_res_wm2 = np.clip((raw_error * stiffness) / self.area, -45.0, 45.0).astype(np.float32)

            X_step = self._pending_features.pop(self.k - 2)
            valid = np.all(np.isfinite(X_step), axis=1) & np.isfinite(q_res_wm2)
            if np.any(valid):
                self.X_buf.append(X_step[valid])
                self.y_buf.append(q_res_wm2[valid])

        self._pending_features[self.k] = self.extract_zone_features(obs_arr, reading, hour, day)
        return super()._decide(obs)