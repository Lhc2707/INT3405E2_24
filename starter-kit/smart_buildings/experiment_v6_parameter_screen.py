"""Screen V6 control parameters on short windows, then test the combined policy."""

import argparse
import hashlib
import json
import math
import random
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gin
import numpy as np
import pandas as pd

from evaluate import (
    DEFAULT_SCENARIOS_DIR,
    SimulationTracker,
    create_building_meta_data,
    hybrid_action_environment,
    run_policy,
    save_data,
)
from evaluate_notebook_v6 import read_policy
from experiment_v6_climate_params import HYSTERESIS_K, TAU_HOURS, THRESHOLD_C, climate_policy
from tune_v3_cma import HOLDOUT_STEPS, METRICS, write_json


STEPS_PER_DAY = 288
SCREEN_DAYS = 5
WARMUP_DAYS = 1
SEED = 42
ANCHOR = {"GAIN_RATE": 0.02}
SCREEN = {
    "temperate": "building_train_8/atlanta_1",
    "hot_dry": "building_train_8/phoenix_4",
    "hot_humid": "building_train_8/singapore_7",
    "cold": "building_train_8/fairbanks_8",
}
HOLDOUT = {
    "temperate": "building_train_2/atlanta_3",
    "hot_dry": "building_train_7/phoenix_3",
    "hot_humid": "building_train_7/singapore_6",
    "cold": "building_train_1/fairbanks_1",
}
LEVELS = {
    "comfort_scale": (0.80, 1.25),
    "electric_scale": (0.85, 1.15),
    "lead_scale": (0.80, 1.20),
    "disturbance_rate": (0.35, 0.70),
}


def weather_cold_share(start, days, warmup=0):
    weather = pd.read_csv("smart_buildings/weather/csv/fairbanks.csv", usecols=["Time", "TempF"])
    times = pd.to_datetime(weather["Time"], format="%Y%m%d-%H%M").astype("int64")
    ticks = pd.date_range(start, periods=(days + warmup) * STEPS_PER_DAY, freq="5min")
    outdoor = np.interp(ticks.astype("int64"), times, (weather["TempF"] - 32) * (5 / 9))
    average = outdoor[0]
    cold = average < THRESHOLD_C
    alpha = -math.expm1(-1 / (TAU_HOURS * 12))
    count = 0
    for i, temp in enumerate(outdoor):
        average += alpha * (temp - average)
        boundary = THRESHOLD_C + HYSTERESIS_K / 2 if cold else THRESHOLD_C - HYSTERESIS_K / 2
        cold = average <= boundary if cold else average < boundary
        count += int(cold and i >= warmup * STEPS_PER_DAY)
    return count / (days * STEPS_PER_DAY)


def scenario_start(scenario):
    config = DEFAULT_SCENARIOS_DIR / scenario / "config.gin"
    return pd.Timestamp(re.search(r"^start_timestamp = '([^']+)'", config.read_text(encoding="utf-8"), re.M)[1])


def trial_windows():
    rng = random.Random(SEED)
    windows = {}
    for climate, scenario in SCREEN.items():
        if climate == "cold":
            winter_starts = pd.date_range("2023-11-19 06:00", "2023-12-12 06:00", freq="1D")
            eligible = [t for t in winter_starts if weather_cold_share(t, SCREEN_DAYS, WARMUP_DAYS) > 0.5]
            start = rng.choice(eligible)
        else:
            start = scenario_start(scenario) + pd.Timedelta(days=rng.randrange(25))
        windows[climate] = {"scenario": scenario, "start": start.isoformat()}
    return windows


def tuned_policy(base, params):
    anchor = climate_policy(base, ANCHOR)

    class TunedPolicy(anchor):
        DISTURBANCE_RATE = params.get("disturbance_rate", base.DISTURBANCE_RATE)

        def _reward_rates(self, hour, day):
            electric, comfort = super()._reward_rates(hour, day)
            return electric * params.get("electric_scale", 1.0), comfort

        def _zone_comfort_weights(self, *args):
            return super()._zone_comfort_weights(*args) * params.get("comfort_scale", 1.0)

        def _compute_jit_lead_hours(self, *args):
            hours = super()._compute_jit_lead_hours(*args)
            return hours * params.get("lead_scale", 1.0)

    return TunedPolicy


def measure(source, settings, scenario, start, steps, warmup, label, params, output):
    folder = DEFAULT_SCENARIOS_DIR / scenario
    gin.clear_config()
    with gin.unlock_config():
        gin.parse_config_file(str(folder / "config.gin"))
        gin.bind_parameter("sim/to_timestamp.date_str", start)
    env = hybrid_action_environment.HybridActionEnvironment()
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    if env.building.simulator.start_timestamp != pd.Timestamp(start):
        raise RuntimeError(f"Start timestamp override did not apply for {scenario}")

    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = tuned_policy(namespace["BreakthroughV4Policy"], params)
    policy = cls(create_building_meta_data(env, folder), env.action_spec(), **settings)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    result = run_policy(env, tracker, policy, warmup + steps)
    if result["num_steps"] != warmup + steps or len(tracker.reward_components) != warmup + steps:
        raise RuntimeError(f"Unexpected episode length in {scenario} {label}: {result['num_steps']}")
    if policy.stats.get("guarded_steps", 0):
        raise RuntimeError(f"Controller fell back in {scenario} {label}: {policy.stats['guarded_steps']}")

    rows = tracker.reward_components[warmup:]
    totals = {
        "score": abs(math.fsum(tracker.rewards[warmup:]) / steps),
        "electricity_usd": math.fsum(row["electricity_energy_cost"] for row in rows),
        "natural_gas_usd": math.fsum(row["natural_gas_energy_cost"] for row in rows),
        "weighted_comfort_penalty": -tracker.productivity_weight * math.fsum(
            row["normalized_productivity_regret"] for row in rows
        ),
        "weighted_energy_penalty": tracker.energy_weight * math.fsum(row["normalized_energy_cost"] for row in rows),
        "weighted_carbon_penalty": tracker.carbon_weight * math.fsum(row["normalized_carbon_emission"] for row in rows),
    }
    loss = math.fsum(totals[key] for key in METRICS if key.endswith("_penalty")) / steps
    if not math.isclose(totals["score"], loss, rel_tol=0, abs_tol=1e-8):
        raise RuntimeError(f"Reward component mismatch in {scenario} {label}")
    keys = [(ts.isoformat(), float(occ)) for ts, occ in zip(
        tracker.timestamps[warmup:], tracker.occupancy[warmup:], strict=True,
    )]
    if output is not None:
        save_data(tracker, output / scenario, label)
    return {
        "metrics": totals,
        "regime_steps_simulated": policy.regime_steps,
        "interval": [keys[0][0], keys[-1][0]],
        "alignment_sha256": hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
    }


def compare(pool, source, settings, windows, variants, steps, warmup, save, checkpoint):
    results = {climate: {} for climate in windows}
    jobs = {
        pool.submit(measure, source, settings, spec["scenario"], spec["start"], steps, warmup, label, params, save):
            (climate, label)
        for climate, spec in windows.items() for label, params in variants.items()
    }
    for job in as_completed(jobs):
        climate, label = jobs[job]
        row = job.result()
        if any(other["alignment_sha256"] != row["alignment_sha256"] for other in results[climate].values()):
            raise ValueError(f"Mismatched timeline or occupancy for {climate} {label}")
        results[climate][label] = row
        print(f"{climate} {label}: {row['metrics']['score']:.9f}, {row['regime_steps_simulated']}", flush=True)
        checkpoint(results)
    return results


def screen_summary(results, variants):
    direction_scores = {}
    for label in variants:
        if label == "gain_only":
            continue
        changes = {
            climate: 100 * (rows[label]["metrics"]["score"] / rows["gain_only"]["metrics"]["score"] - 1)
            for climate, rows in results.items()
        }
        direction_scores[label] = {
            "delta_pct_by_climate": changes,
            "mean_delta_pct": math.fsum(changes.values()) / len(changes),
            "climates_improved": sum(value < 0 for value in changes.values()),
        }
    selected = {}
    for key in LEVELS:
        choices = (f"{key}_low", f"{key}_high")
        eligible = [label for label in choices if direction_scores[label]["mean_delta_pct"] < 0
                    and direction_scores[label]["climates_improved"] >= 2]
        if eligible:
            best = min(eligible, key=lambda label: direction_scores[label]["mean_delta_pct"])
            selected.update(variants[best])
    return direction_scores, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--stage", choices=("screen", "holdout", "both"), default="both")
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results/v6_parameter_screen")
    path = root / "comparison.json"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage in ("screen", "both"):
            windows = trial_windows()
            variants = {"gain_only": {}}
            for key, (low, high) in LEVELS.items():
                variants[f"{key}_low"] = {key: low}
                variants[f"{key}_high"] = {key: high}
            report = {
                "notebook_sha256": digest, "settings": settings, "gain_anchor": ANCHOR,
                "seed": SEED, "screen_days": SCREEN_DAYS, "warmup_days": WARMUP_DAYS,
                "screen_windows": windows, "variants": variants,
            }

            def screen_checkpoint(rows):
                report["screen"] = rows
                write_json(path, report)

            print(f"Screen windows: {windows}", flush=True)
            results = compare(pool, source, settings, windows, variants, SCREEN_DAYS * STEPS_PER_DAY,
                              WARMUP_DAYS * STEPS_PER_DAY, None, screen_checkpoint)
            report["directions"], report["selected"] = screen_summary(results, variants)
            write_json(path, report)
            print(f"Selected: {report['selected']}", flush=True)

        if args.stage in ("holdout", "both"):
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["notebook_sha256"] != digest:
                raise ValueError("Screen and holdout must use the same V6 version")
            windows = {climate: {"scenario": scenario, "start": scenario_start(scenario).isoformat()}
                       for climate, scenario in HOLDOUT.items()}
            expected_cold = weather_cold_share(windows["cold"]["start"], days=30)
            if expected_cold <= 0.5:
                raise ValueError("The selected Fairbanks month is not predominantly cold")
            report.update(holdout_windows=windows, holdout_days=30, expected_fairbanks_cold_share=expected_cold)

            def holdout_checkpoint(rows):
                report["holdout"] = rows
                write_json(path, report)

            print(f"Holdout windows: {windows}; predicted cold share: {expected_cold:.3f}", flush=True)
            labels = {"gain_only": {}, "combined": report["selected"]}
            results = compare(pool, source, settings, windows, labels, HOLDOUT_STEPS, 0,
                              root / "holdout", holdout_checkpoint)
            for row in results["cold"].values():
                if row["regime_steps_simulated"]["cold"] <= HOLDOUT_STEPS / 2:
                    raise RuntimeError("Fairbanks was not predominantly cold during simulation")
            report["holdout_aggregate"] = {
                label: {
                    key: math.fsum(rows[label]["metrics"][key] for rows in results.values())
                    / (len(results) if key == "score" else 1)
                    for key in METRICS
                }
                for label in labels
            }
            write_json(path, report)


if __name__ == "__main__":
    main()
