"""Test climate-specific V6 thermal estimator and comfort margin parameters."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from evaluate_notebook_v6 import baseline, read_policy
from tune_v3_cma import HOLDOUT_STEPS, METRICS, rollout, write_json


SCENARIOS = (
    "building_train_8/atlanta_1",
    "building_train_8/phoenix_4",
    "building_train_8/singapore_7",
    "building_train_8/fairbanks_8",
)
VARIANTS = {
    "mild_gain": {"GAIN_RATE": 0.02},
    "mild_margin": {"MARGIN_SIGMA": 0.40},
}
THRESHOLD_C = -16.0
HYSTERESIS_K = 4.0
TAU_HOURS = 24.0


def climate_policy(base, mild_params):
    """Apply parameter overrides before the normal V6 step in mild weather."""
    original = {name: getattr(base, name) for name in mild_params}
    threshold_k = THRESHOLD_C + 273.15
    half_band = HYSTERESIS_K / 2
    alpha = -math.expm1(-base.STEP_SECONDS / (TAU_HOURS * 3600))

    class ClimatePolicy(base):
        def reset(self):
            super().reset()
            self.regime = "cold"
            self.regime_steps = {"cold": 0, "mild": 0}
            self.outdoor_average = None
            for name, value in original.items():
                setattr(self, name, value)

        def _decide(self, obs):
            arr = np.asarray(obs, dtype=float).reshape(-1)
            readings = [
                self._kelvin(arr[col], "outside_air_temperature_sensor", np.nan)
                for col in self.outside_col if col is not None and np.isfinite(arr[col])
            ]
            valid = [reading for reading in readings if np.isfinite(reading)]
            if valid:
                outdoor = float(np.mean(valid))
                if self.outdoor_average is None:
                    self.outdoor_average = outdoor
                    self.regime = "cold" if outdoor < threshold_k else "mild"
                else:
                    self.outdoor_average += alpha * (outdoor - self.outdoor_average)
                    if self.regime == "mild" and self.outdoor_average < threshold_k - half_band:
                        self.regime = "cold"
                    elif self.regime == "cold" and self.outdoor_average > threshold_k + half_band:
                        self.regime = "mild"
            tuning = mild_params if self.regime == "mild" else original
            for name, value in tuning.items():
                setattr(self, name, value)
            self.regime_steps[self.regime] += 1
            return super()._decide(obs)

    return ClimatePolicy


def run(source, settings, scenario, label, output, saved_baseline):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = climate_policy(namespace["BreakthroughV4Policy"], VARIANTS[label])
    policy = None

    def build(metadata, action_spec):
        nonlocal policy
        policy = cls(metadata, action_spec, **settings)
        return policy

    metrics, keys = rollout(scenario, {}, HOLDOUT_STEPS, output, label, policy_class=build)
    control = baseline(saved_baseline, keys)
    return {
        "metrics": metrics,
        "v6": control,
        "v6_saved_run": str(saved_baseline),
        "delta_vs_v6": {metric: metrics[metric] - control[metric] for metric in METRICS},
        "regime_steps": policy.regime_steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    output = root / "v6_climate_params_ab"
    previous = json.loads((root / "v6_combined_climate_ab/comparison.json").read_text(encoding="utf-8"))
    if previous["notebook_sha256"] != digest or previous["steps"] != HOLDOUT_STEPS:
        raise ValueError("Saved V6 rollouts use a different notebook or duration")
    saved = {s: Path(previous["scenarios"][s]["v6"]["saved_run"]) for s in SCENARIOS}
    for folder in saved.values():
        if not (folder / "reward_components.csv").is_file() or not (folder / "summary.json").is_file():
            raise FileNotFoundError(f"Saved V6 rollout incomplete in {folder}")

    report = {
        "steps": HOLDOUT_STEPS,
        "notebook_sha256": digest,
        "submitted_settings": settings,
        "regime": {"threshold_c": THRESHOLD_C, "hysteresis_K": HYSTERESIS_K, "tau_hours": TAU_HOURS},
        "mild_variants": VARIANTS,
        "scenarios": {s: {} for s in SCENARIOS},
    }
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(run, source, settings, s, label, output, saved[s]): (s, label)
            for s in SCENARIOS for label in VARIANTS
        }
        for job in as_completed(jobs):
            scenario, label = jobs[job]
            result = job.result()
            report["scenarios"][scenario][label] = result
            write_json(output / "comparison.json", report)
            print(f"{scenario} {label}: {result['metrics']['score']:.9f}, {result['regime_steps']}", flush=True)

    report["aggregate"] = {}
    for label in ("v6", *VARIANTS):
        metrics = [
            rows["mild_gain"]["v6"] if label == "v6" else rows[label]["metrics"]
            for rows in report["scenarios"].values()
        ]
        report["aggregate"][label] = {
            metric: math.fsum(row[metric] for row in metrics) / (len(metrics) if metric == "score" else 1)
            for metric in METRICS
        }
    write_json(output / "comparison.json", report)


if __name__ == "__main__":
    main()
