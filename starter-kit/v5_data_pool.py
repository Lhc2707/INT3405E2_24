#!/usr/bin/env python3
"""Exhaustive, RAM-Safe Lazy-Loading Data Pool for V5 PPO (`v5_data_pool.py`).

Builds and manages two zero-RAM-overhead scenario metadata pools (`ScenarioMeta`
contains ONLY lightweight paths and scalar metadata — NEVER live simulator or
NumPy array objects):

1. Fixed OOD Validation Benchmark (`VAL_8_SCENARIOS`):
   Exact 8 stratified 30-day scenarios matching `V4-Core` (`0.011174/step` @ 8640,
   `0.011954/step` @ 2880) for 1-to-1 apples-to-apples evaluation:
     - `building_train_1/atlanta_2`
     - `building_train_2/denver_8`
     - `building_train_8/fairbanks_8`
     - `building_train_4/phoenix_8`
     - `building_train_8/phoenix_4`
     - `building_train_1/fairbanks_1`
     - `building_train_5/singapore_4`
     - `building_train_7/atlanta_8`

2. Exhaustive Training Pools:
   - `pool="ood"`:
     All 22 remaining shipped `config.gin` scenarios (disjoint from `VAL_8_SCENARIOS`)
     + 28 procedurally generated buildings (`DEFAULT_RANGES`: `30..135` zones,
     `2..4` floors, Latin-Hypercube materials `U in [1.0, 2.2]`, diverse wall/slab
     densities, `work_occupancy in {1, 2}`) paired across ALL 6 climate stations
     (`atlanta`, `denver`, `fairbanks`, `minneapolis`, `phoenix`, `singapore`) using
     weather strips disjoint from `VAL_8_SCENARIOS` -> 50 OOD training scenarios.
   - `pool="full_all"`:
     All 30/30 shipped `config.gin` scenarios + all 28 procedural scenarios
     -> 58 scenarios for final Kaggle submission fine-tuning.

3. Rollout Data Augmentation & Difficulty-Weighted Sampling:
   - Random sub-window slicing `1152..2016` steps (4..7 days, covering weekdays
     and weekends) with randomized occupancy & convection seeds.
   - `occupancy_normalization_constant in {0.0, 125.0}` (85% `0.0`, 15% `125.0`).
   - Difficulty-weighted sampling derived from `baseline_returns.json` and
     climate/envelope physics severity (subarctic deep freeze, 45C desert peak,
     24/7 tropical cooling, high-`U` leaky facades).
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Exact 8-scenario stratified OOD benchmark matching `eval_v4.py`
VAL_8_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "atlanta_2"),
    ("building_train_2", "denver_8"),
    ("building_train_8", "fairbanks_8"),
    ("building_train_4", "phoenix_8"),
    ("building_train_8", "phoenix_4"),
    ("building_train_1", "fairbanks_1"),
    ("building_train_5", "singapore_4"),
    ("building_train_7", "atlanta_8"),
)

VAL_8_KEYS: frozenset[str] = frozenset(f"{b}/{w}" for b, w in VAL_8_SCENARIOS)
VAL_8_WEATHER_STRIPS: frozenset[str] = frozenset(w for _, w in VAL_8_SCENARIOS)


@dataclasses.dataclass(frozen=True)
class ScenarioMeta:
    """Ultra-lightweight immutable metadata record (< 500 bytes, zero arrays/envs)."""

    scenario_id: str
    building: str
    weather: str
    station: str
    gin_path: str
    scenario_dir: str
    est_zones: int
    est_ahus: int
    num_floors: int
    work_occupancy: int
    facade_u: float
    exterior_conductivity: float
    interior_mass_density: float
    interior_wall_density: float
    baseline_ref_loss: float
    sampling_weight: float
    is_procedural: bool


@dataclasses.dataclass(frozen=True)
class RolloutSliceSpec:
    """Single episode slice instruction passed to a worker on `reset()`."""

    scenario: ScenarioMeta
    start_offset_steps: int
    episode_steps: int
    seed_offset: int
    occ_norm: float


def _parse_float(text: str, pattern: str, default: float) -> float:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else default


def _parse_int(text: str, pattern: str, default: int) -> int:
    m = re.search(pattern, text)
    return int(m.group(1)) if m else default


def _extract_gin_metadata(
    gin_path: Path,
    baseline_returns: dict[str, dict[str, float]],
    is_procedural: bool,
    num_floors_hint: int = 0,
) -> ScenarioMeta:
    """Parse lightweight scalar physics metadata directly from `config.gin` text."""
    scenario_dir = gin_path.parent
    weather = scenario_dir.name
    building = scenario_dir.parent.name
    scenario_id = f"{building}/{weather}"
    station = re.sub(r"_\d+$", "", weather)

    text = gin_path.read_text(encoding="utf-8", errors="ignore")
    k_ext = _parse_float(text, r"exterior_cv_conductivity\s*=\s*([0-9.]+)", 0.21)
    facade_u = 1.0 / (0.1 / max(k_ext, 1e-4) + 0.299)
    mass_dens = _parse_float(text, r"interior_mass_cv_density\s*=\s*([0-9.]+)", 23.0)
    wall_dens = _parse_float(text, r"interior_wall_cv_density\s*=\s*([0-9.]+)", 160.0)
    work_occ = _parse_int(text, r"work_occupancy\s*=\s*(\d+)", 2)

    ahu_lines = re.findall(r"ahu_(\d+)_rooms\s*=\s*\[([^\]]*)\]", text)
    est_ahus = max(1, len(ahu_lines))
    room_count = 0
    for _, rooms_blob in ahu_lines:
        room_count += len(re.findall(r"'room_\d+'", rooms_blob))
    est_zones = max(1, room_count)

    num_floors = num_floors_hint
    if num_floors <= 0:
        b_yaml = gin_path.parents[3] / "buildings" / f"{building}.yaml"
        if b_yaml.exists():
            try:
                b_cfg = yaml.safe_load(b_yaml.read_text(encoding="utf-8")) or {}
                num_floors = int(b_cfg.get("floor_plan", {}).get("num_floors", 2))
            except Exception:
                num_floors = 2
        else:
            num_floors = 2

    # Compute difficulty weight from baseline_returns.json (if available) or physics severity
    b_entry = baseline_returns.get(scenario_id)
    if b_entry:
        best_base_loss = min(
            abs(float(b_entry.get("fixed_setpoint", -400.0))),
            abs(float(b_entry.get("pid", -400.0))),
            abs(float(b_entry.get("pid_water", -400.0))),
        )
    else:
        best_base_loss = _estimate_weather_physics_loss(
            station=station,
            weather=weather,
            facade_u=facade_u,
            est_zones=est_zones,
            text=text,
        )

    # Emphasize high-loss / extreme climate & leaky-envelope scenarios without starving mild TOU arbitrage ones
    weight = float(np.clip((best_base_loss / 260.0) ** 0.42, 0.75, 2.75))
    if facade_u >= 1.75:
        weight = min(2.85, weight * 1.12)
    if est_zones >= 75:
        weight = min(2.85, weight * 1.08)

    return ScenarioMeta(
        scenario_id=scenario_id,
        building=building,
        weather=weather,
        station=station,
        gin_path=str(gin_path.resolve()),
        scenario_dir=str(scenario_dir.resolve()),
        est_zones=est_zones,
        est_ahus=est_ahus,
        num_floors=num_floors,
        work_occupancy=work_occ,
        facade_u=round(facade_u, 4),
        exterior_conductivity=round(k_ext, 4),
        interior_mass_density=round(mass_dens, 4),
        interior_wall_density=round(wall_dens, 4),
        baseline_ref_loss=round(best_base_loss, 2),
        sampling_weight=round(weight, 4),
        is_procedural=is_procedural,
    )


def _estimate_weather_physics_loss(
    station: str,
    weather: str,
    facade_u: float,
    est_zones: int,
    text: str,
) -> float:
    """Physics-based difficulty estimate for procedurally generated scenarios."""
    m = re.search(r"start_timestamp\s*=\s*'(\d{4})-(\d{2})-(\d{2})", text)
    month = int(m.group(2)) if m else 6

    # Station x Month thermal severity index matching observed baseline_returns scale
    base = 260.0
    if station == "fairbanks":
        if month in (12, 1, 2):
            base = 1250.0
        elif month in (10, 11, 3):
            base = 680.0
        else:
            base = 240.0
    elif station == "minneapolis":
        if month in (12, 1, 2):
            base = 920.0
        elif month in (11, 3, 7, 8):
            base = 520.0
        else:
            base = 310.0
    elif station == "phoenix":
        if month in (6, 7, 8, 9):
            base = 1150.0
        elif month in (5, 10):
            base = 560.0
        else:
            base = 270.0
    elif station == "singapore":
        base = 540.0
    elif station == "denver":
        if month in (11, 12, 1, 2):
            base = 560.0
        else:
            base = 300.0
    elif station == "atlanta":
        if month in (12, 1, 2, 7, 8):
            base = 420.0
        else:
            base = 250.0

    u_factor = (facade_u / 1.45) ** 0.85
    z_factor = (max(30, est_zones) / 50.0) ** 0.20
    return float(base * u_factor * z_factor)


def resolve_smart_buildings_root(custom_root: Path | str | None = None) -> Path:
    """Locate `smart_buildings` root locally or inside `/kaggle/input`."""
    if custom_root is not None:
        p = Path(custom_root)
        if (p / "smart_buildings").exists():
            return (p / "smart_buildings").resolve()
        if p.exists():
            return p.resolve()

    local_sb = PROJECT_ROOT / "smart_buildings"
    if local_sb.exists():
        return local_sb.resolve()

    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        for root, dirs, _ in os.walk(kaggle_in):
            if "smart_buildings" in dirs:
                return (Path(root) / "smart_buildings").resolve()
            if "training_scenarios" in dirs and "weather" in dirs:
                return Path(root).resolve()

    raise FileNotFoundError("Could not locate `smart_buildings` directory.")


def default_procedural_cache_dir() -> Path:
    """Return a writable directory for cached procedural `config.gin` scenarios."""
    env_override = os.environ.get("V5_PROCEDURAL_DIR")
    if env_override:
        return Path(env_override).resolve()

    # On Kaggle, `/kaggle/input` is read-only; keep procedural files in `/tmp` so `/kaggle/working` stays clean for weights!
    if Path("/kaggle/working").exists():
        return Path("/tmp/v5_procedural_scenarios").resolve()

    return (PROJECT_ROOT / "v5_procedural_scenarios").resolve()


def _select_extreme_diverse_weathers(weather_dir: Path, count: int) -> list[Path]:
    """Select `count` weather presets stratified across all 6 stations, prioritizing non-Val strips & extremes."""
    all_yamls = sorted(weather_dir.glob("*.yaml"))
    if not all_yamls:
        raise FileNotFoundError(f"No weather YAMLs found in {weather_dir}")

    # Group by station and inspect start month so we cover winter, summer, and shoulder transitions
    by_station: dict[str, list[tuple[int, str, Path]]] = {}
    for y_path in all_yamls:
        stem = y_path.stem
        if stem in VAL_8_WEATHER_STRIPS:
            continue
        station = re.sub(r"_\d+$", "", stem)
        try:
            cfg = yaml.safe_load(y_path.read_text(encoding="utf-8")) or {}
            ts_str = str(cfg.get("start_timestamp", "2023-06-01"))
            m = re.search(r"\d{4}-(\d{2})-", ts_str)
            month = int(m.group(1)) if m else 6
        except Exception:
            month = 6

        # Rank extreme months first per climate so procedural scenarios stress-test edge physics
        if station in ("fairbanks", "minneapolis", "denver"):
            extremeness = 0 if month in (12, 1, 2) else (1 if month in (10, 11, 3) else 2)
        elif station == "phoenix":
            extremeness = 0 if month in (6, 7, 8, 9) else (1 if month in (4, 5, 10) else 2)
        else:
            extremeness = 0 if month in (4, 5, 7, 8, 1, 11) else 1
        by_station.setdefault(station, []).append((extremeness, stem, y_path))

    for st in by_station:
        by_station[st].sort(key=lambda item: (item[0], item[1]))

    stations = sorted(by_station.keys())
    chosen: list[Path] = []
    idx_per_station = {st: 0 for st in stations}
    while len(chosen) < count and stations:
        for st in stations:
            if len(chosen) >= count:
                break
            lst = by_station[st]
            if not lst:
                continue
            pick = lst[idx_per_station[st] % len(lst)][2]
            idx_per_station[st] += 1
            chosen.append(pick)
    return chosen


def ensure_procedural_scenarios(
    sb_root: Path | None = None,
    cache_dir: Path | None = None,
    target_count: int = 28,
    start_seed: int = 510,
) -> list[Path]:
    """Deterministically materialize `target_count` diverse procedural scenarios if not already cached.

    Covers `DEFAULT_RANGES`: `30..135` zones, `2..4` floors, Latin-Hypercube
    envelope `U in [1.0, 2.2]`, diverse partition/slab densities, `work_occupancy in {1, 2}`,
    and all 6 weather stations (including unseen `minneapolis`).
    """
    sb_dir = resolve_smart_buildings_root(sb_root)
    out_root = (cache_dir or default_procedural_cache_dir()).resolve()
    manifest_path = out_root / "v5_procedural_manifest.json"

    if target_count <= 0:
        return []

    # Fast path: reuse already-generated procedural scenarios on disk (< 2 ms, zero simulator imports)
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            gin_paths = [Path(p) for p in manifest.get("gin_paths", [])]
            if len(gin_paths) >= target_count and all(p.exists() for p in gin_paths[:target_count]):
                for gp in gin_paths[:target_count]:
                    gt = gp.read_text(encoding="utf-8")
                    if "\\" in gt:
                        st_name = re.sub(r"_\d+$", "", gp.parent.name)
                        abs_w_csv = (sb_dir / "weather" / "csv" / f"{st_name}.csv").resolve()
                        gt_fixed = re.sub(
                            r"""weather_csv_path\s*=\s*['"][^'"]+['"]""",
                            f"weather_csv_path = '{abs_w_csv.as_posix()}'",
                            gt,
                        )
                        gt_fixed = re.sub(
                            r'metrics_path\s*=\s*"[^"]+"',
                            f'metrics_path = "{(gp.parent / "metrics").as_posix()}"',
                            gt_fixed,
                        )
                        if gt_fixed != gt:
                            gp.write_text(gt_fixed, encoding="utf-8")
                return gin_paths[:target_count]
        except Exception:
            pass

    # Lazy-import generator utilities only when building cache for the first time
    from smart_buildings.run_floor_generator import DEFAULT_RANGES, generate_config
    from smart_buildings.smart_control.utils.materials import draw_materials, facade_u
    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas,
        generate_scenario_from_config,
        load_scenario_from_parts,
        scenario_config_from_dict,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    bldg_yaml_dir = out_root / "_building_yamls"
    bldg_yaml_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Find `target_count` geometry-validated seeds spanning 30..135 zones, 2..4 floors, occ {1, 2}
    from smart_buildings.smart_control.utils.scenario_generator import (
        CONTROL_VOLUME_CM,
        _check_generated_zone_areas,
        _create_floor_plan_generator,
        _floor_plan_generation_lock,
    )

    valid_configs: list[tuple[int, dict[str, Any], int]] = []
    candidate_seed = start_seed
    max_seed = start_seed + max(400, target_count * 14)

    # Sample footprints matching competition building CV scale (305..465 x 180..315, 2..4 floors)
    # so generated buildings span the full 30..135 room range while keeping CV grids <= 560k CVs (~450-680 MB RSS/worker)!
    while len(valid_configs) < target_count and candidate_seed < max_seed:
        b_name = f"building_proc_{candidate_seed:04d}"
        tier = len(valid_configs) % 3
        ranges = dict(DEFAULT_RANGES)
        if tier == 0:
            # Compact 30..50 zone tier
            ranges["width"] = (305, 385)
            ranges["height"] = (180, 235)
            ranges["num_floors"] = (2, 3)
            ranges["min_room_size"] = (27, 42)
        elif tier == 1:
            # Medium 50..90 zone tier
            ranges["width"] = (350, 435)
            ranges["height"] = (200, 285)
            ranges["num_floors"] = (2, 4)
            ranges["min_room_size"] = (25, 36)
        else:
            # Large 90..135 zone tier (compact CVs -> fast solver & <720 MB RSS!)
            ranges["width"] = (380, 465)
            ranges["height"] = (230, 310)
            ranges["num_floors"] = (3, 4)
            ranges["min_room_size"] = (23, 29)
            ranges["room_size_span"] = (10, 13)
        cfg = generate_config(
            name=b_name,
            seed=candidate_seed,
            building_shape="composite",
            **ranges,
        )
        # Ensure balanced coverage of work_occupancy in {1, 2}
        cfg["simulation"]["occupants_per_zone"] = 1 if (len(valid_configs) % 2 == 1) else 2

        try:
            sc_cfg = scenario_config_from_dict(cfg)
            with _floor_plan_generation_lock:
                random.seed(sc_cfg.seed)
                np.random.seed(sc_cfg.seed)
                gen = _create_floor_plan_generator(sc_cfg.floor_plan)
                gen.generate()
                _check_generated_zone_areas(gen, CONTROL_VOLUME_CM, sc_cfg.seed)
                labels, _ = gen.get_room_labels()
                counts = np.bincount(np.asarray(labels).ravel())
                n_zones = int(np.sum(counts[1:] > 0))
            if 30 <= n_zones <= 135:
                valid_configs.append((candidate_seed, cfg, int(cfg["floor_plan"]["num_floors"])))
        except ValueError:
            pass
        candidate_seed += 1

    if not valid_configs:
        return []

    # Step 2: Assign stratified Latin-Hypercube materials across all `len(valid_configs)` buildings (`U in [1.03, 2.15]`)
    digest = hashlib.sha256(repr([s for s, _, _ in valid_configs]).encode()).digest()
    mat_rng = random.Random(int.from_bytes(digest[:8], "big"))
    materials_batch = draw_materials(mat_rng, len(valid_configs))

    weather_dir = sb_dir / "weather"
    chosen_weathers = _select_extreme_diverse_weathers(weather_dir, len(valid_configs))

    gin_paths: list[Path] = []
    records: list[dict[str, Any]] = []
    cwd_before = Path.cwd()
    # Scenario generator writes relative `smart_buildings/weather/csv/...` paths from starter-kit root
    repo_parent = sb_dir.parent
    try:
        os.chdir(repo_parent)
        for idx, ((seed, cfg, n_floors), mats, w_yaml) in enumerate(
            zip(valid_configs, materials_batch, chosen_weathers)
        ):
            cfg["materials"] = mats
            b_yaml_path = bldg_yaml_dir / f"{cfg['name']}.yaml"
            b_yaml_path.write_text(
                yaml.dump(cfg, default_flow_style=False, sort_keys=False),
                encoding="utf-8",
            )
            sc_cfg = load_scenario_from_parts(
                b_yaml_path.as_posix(),
                w_yaml.as_posix(),
                output_base_dir=out_root.as_posix(),
            )
            res = generate_scenario_from_config(sc_cfg)
            sc_out_dir = Path(res["output_dir"]).resolve()
            gin_file = sc_out_dir / "config.gin"

            # Make weather_csv_path, floor_plan_filepath, zone_map_filepath, and metrics_path POSIX-safe for gin
            gin_text = gin_file.read_text(encoding="utf-8")
            st_name = re.sub(r"_\d+$", "", w_yaml.stem)
            abs_weather_csv = (sb_dir / "weather" / "csv" / f"{st_name}.csv").resolve()
            if abs_weather_csv.exists():
                gin_text = re.sub(
                    r"""weather_csv_path\s*=\s*['"][^'"]+['"]""",
                    f"weather_csv_path = '{abs_weather_csv.as_posix()}'",
                    gin_text,
                )
            gin_text = re.sub(
                r'floor_plan_filepath\s*=\s*"[^"]+"',
                f'floor_plan_filepath = "{(sc_out_dir / "floor_plan.npy").as_posix()}"',
                gin_text,
            )
            gin_text = re.sub(
                r'zone_map_filepath\s*=\s*"[^"]+"',
                f'zone_map_filepath = "{(sc_out_dir / "zone_map.npy").as_posix()}"',
                gin_text,
            )
            gin_text = re.sub(
                r'metrics_path\s*=\s*"[^"]+"',
                f'metrics_path = "{(sc_out_dir / "metrics").as_posix()}"',
                gin_text,
            )
            gin_file.write_text(gin_text, encoding="utf-8")

            gin_paths.append(gin_file)
            records.append({
                "seed": seed,
                "building": cfg["name"],
                "weather": w_yaml.stem,
                "num_floors": n_floors,
                "work_occupancy": cfg["simulation"]["occupants_per_zone"],
                "facade_u": round(facade_u(mats), 4),
                "gin_path": str(gin_file),
            })
    finally:
        os.chdir(cwd_before)
        gc.collect()

    manifest_path.write_text(
        json.dumps(
            {
                "target_count": target_count,
                "generated_count": len(gin_paths),
                "gin_paths": [str(p) for p in gin_paths],
                "records": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return gin_paths


class V5DataPool:
    """Zero-env-in-RAM scenario pool with OOD / Full modes & difficulty-weighted rollout sampling."""

    def __init__(
        self,
        pool_mode: str = "ood",
        procedural_count: int = 28,
        sb_root: Path | str | None = None,
        procedural_cache_dir: Path | str | None = None,
        min_window_steps: int = 1152,
        max_window_steps: int = 2016,
        occ_norm_125_prob: float = 0.15,
    ) -> None:
        if pool_mode not in ("ood", "full_all", "val_only"):
            raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'ood', 'full_all', or 'val_only'.")

        self.pool_mode = pool_mode
        self.procedural_count = int(procedural_count)
        self.min_window_steps = int(min_window_steps)
        self.max_window_steps = int(max_window_steps)
        self.occ_norm_125_prob = float(occ_norm_125_prob)

        self.sb_root = resolve_smart_buildings_root(sb_root)
        self.baseline_returns = self._load_baseline_returns()

        # Scan all 30 shipped `config.gin` scenarios (metadata only — zero env instantiation!)
        shipped_dir = self.sb_root / "training_scenarios"
        shipped_gins = sorted(shipped_dir.glob("*/*/config.gin"))
        all_shipped_metas = [
            _extract_gin_metadata(g, self.baseline_returns, is_procedural=False)
            for g in shipped_gins
        ]
        by_id = {m.scenario_id: m for m in all_shipped_metas}

        self.val_scenarios: list[ScenarioMeta] = [
            by_id[f"{b}/{w}"] for b, w in VAL_8_SCENARIOS if f"{b}/{w}" in by_id
        ]
        shipped_ood = [m for m in all_shipped_metas if m.scenario_id not in VAL_8_KEYS]

        if pool_mode == "val_only":
            self.procedural_scenarios: list[ScenarioMeta] = []
            self.train_scenarios: list[ScenarioMeta] = list(self.val_scenarios)
        else:
            proc_gins = ensure_procedural_scenarios(
                sb_root=self.sb_root,
                cache_dir=Path(procedural_cache_dir) if procedural_cache_dir else None,
                target_count=self.procedural_count,
            )
            # Recover floor count hints from manifest if available
            floor_hints: dict[str, int] = {}
            if proc_gins:
                m_path = proc_gins[0].parents[2] / "v5_procedural_manifest.json"
                if m_path.exists():
                    try:
                        m_data = json.loads(m_path.read_text(encoding="utf-8"))
                        for rec in m_data.get("records", []):
                            floor_hints[f"{rec['building']}/{rec['weather']}"] = int(rec.get("num_floors", 2))
                    except Exception:
                        pass

            self.procedural_scenarios = [
                _extract_gin_metadata(
                    g,
                    self.baseline_returns,
                    is_procedural=True,
                    num_floors_hint=floor_hints.get(f"{g.parent.parent.name}/{g.parent.name}", 0),
                )
                for g in proc_gins
            ]

            if pool_mode == "ood":
                self.train_scenarios = shipped_ood + self.procedural_scenarios
            else:  # full_all
                self.train_scenarios = all_shipped_metas + self.procedural_scenarios

        weights = np.array([max(1e-3, s.sampling_weight) for s in self.train_scenarios], dtype=np.float64)
        self.sampling_probs = weights / np.sum(weights)

    def _load_baseline_returns(self) -> dict[str, dict[str, float]]:
        candidates = [
            PROJECT_ROOT / "baseline_returns.json",
            self.sb_root.parent / "baseline_returns.json",
        ]
        for c in candidates:
            if c.exists():
                try:
                    return json.loads(c.read_text(encoding="utf-8"))
                except Exception:
                    pass
        return {}

    def sample_rollout_spec(
        self,
        rng: np.random.Generator,
        *,
        full_episode_steps: int = 8640,
    ) -> RolloutSliceSpec:
        """Sample one training scenario + random 4-7 day sub-window + random occ_norm & seed."""
        idx = int(rng.choice(len(self.train_scenarios), p=self.sampling_probs))
        sc = self.train_scenarios[idx]

        # Window length in multiples of 12 steps (1 hour) within [1152, 2016] (4..7 days)
        min_h = max(1, self.min_window_steps // 12)
        max_h = max(min_h, self.max_window_steps // 12)
        ep_steps = int(rng.integers(min_h, max_h + 1)) * 12
        ep_steps = min(ep_steps, full_episode_steps)

        max_offset = max(0, full_episode_steps - ep_steps)
        # Align start offset to 6-hour (72-step) boundaries (`00:00, 06:00, 12:00, 18:00`) across all 30 days
        max_blocks = max_offset // 72
        start_offset = int(rng.integers(0, max_blocks + 1)) * 72

        seed_offset = int(rng.integers(1, 100_000))
        occ_norm = 125.0 if float(rng.random()) < self.occ_norm_125_prob else 0.0

        return RolloutSliceSpec(
            scenario=sc,
            start_offset_steps=start_offset,
            episode_steps=ep_steps,
            seed_offset=seed_offset,
            occ_norm=occ_norm,
        )

    def summary_dict(self) -> dict[str, Any]:
        """Return compact summary statistics for logging and verification."""
        zones = [s.est_zones for s in self.train_scenarios]
        ahus = [s.est_ahus for s in self.train_scenarios]
        u_vals = [s.facade_u for s in self.train_scenarios]
        floors = sorted({s.num_floors for s in self.train_scenarios})
        occs = sorted({s.work_occupancy for s in self.train_scenarios})
        stations: dict[str, int] = {}
        for s in self.train_scenarios:
            stations[s.station] = stations.get(s.station, 0) + 1
        return {
            "pool_mode": self.pool_mode,
            "val_count": len(self.val_scenarios),
            "train_total_count": len(self.train_scenarios),
            "train_shipped_count": sum(1 for s in self.train_scenarios if not s.is_procedural),
            "train_procedural_count": sum(1 for s in self.train_scenarios if s.is_procedural),
            "val_overlap_in_ood": sum(1 for s in self.train_scenarios if s.scenario_id in VAL_8_KEYS),
            "zone_range": [min(zones), max(zones)] if zones else [0, 0],
            "ahu_range": [min(ahus), max(ahus)] if ahus else [0, 0],
            "facade_u_range": [round(min(u_vals), 3), round(max(u_vals), 3)] if u_vals else [0.0, 0.0],
            "floors_covered": floors,
            "work_occupancy_covered": occs,
            "stations_distribution": stations,
        }


if __name__ == "__main__":
    import psutil

    proc = psutil.Process(os.getpid())
    for mode in ("ood", "full_all"):
        pool = V5DataPool(pool_mode=mode, procedural_count=28)
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        print(f"=== V5DataPool(mode={mode!r}) | Process RSS = {rss_mb:.1f} MB ===")
        print(json.dumps(pool.summary_dict(), indent=2))
        rng = np.random.default_rng(42)
        for i in range(3):
            spec = pool.sample_rollout_spec(rng)
            print(
                f"  Sample {i+1}: {spec.scenario.scenario_id:38s} | "
                f"zones={spec.scenario.est_zones:3d}, AHUs={spec.scenario.est_ahus:2d}, "
                f"floors={spec.scenario.num_floors}, occ={spec.scenario.work_occupancy}, "
                f"U={spec.scenario.facade_u:.2f}, w={spec.scenario.sampling_weight:.2f} | "
                f"offset={spec.start_offset_steps:4d}, len={spec.episode_steps:4d}, C={spec.occ_norm}"
            )
