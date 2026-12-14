"""Compare V6, risk-based early heat, cooling lookahead, and both modules."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from evaluate_notebook_v6 import baseline, read_policy
from tune_v3_cma import HOLDOUT_STEPS, rollout, write_json
from v6_cooling_lookahead import FORECAST_STEPS, make_cooling_lookahead_policy
from v6_early_heat import EARLY_MINUTES, MIN_EXPECTED_GAIN_K, RISK_SHORTFALL_K, make_early_heat_policy


SCENARIOS = (
    "building_train_4/denver_2",
    "building_train_8/fairbanks_8",
    "building_train_8/atlanta_1",
    "building_train_8/phoenix_4",
    "building_train_8/singapore_7",
)
LABELS = ("v6", "early_risk", "cooling_lookahead", "combined")
METRICS = ("score", "electricity_usd", "natural_gas_usd", "weighted_comfort_penalty")


def run(source, settings, scenario, label, output):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = namespace["BreakthroughV4Policy"]
    if label in ("cooling_lookahead", "combined"):
        cls = make_cooling_lookahead_policy(cls)
    if label in ("early_risk", "combined"):
        cls = make_early_heat_policy(cls, risk_only=True)
    policy = None

    def build(metadata, action_spec):
        nonlocal policy
        policy = cls(metadata, action_spec, **settings)
        return policy

    metrics, keys = rollout(scenario, {}, HOLDOUT_STEPS, output, label, policy_class=build)
    diagnostics = {}
    if label in ("early_risk", "combined"):
        diagnostics["early_heat_advances"] = sum(item["advance"] for item in policy.early_heat_decisions)
        diagnostics["early_heat_checks"] = len(policy.early_heat_decisions)
    if label in ("cooling_lookahead", "combined"):
        diagnostics["cooling_searches"] = policy.cooling_checked
        diagnostics["cooling_reranked"] = policy.cooling_changed
    return metrics, keys, diagnostics


def saved_runs(root, digest):
    folders = {
        name: root / name for name in (
            "notebook_v6_vs_v3", "v6_early_heat_ab", "v6_early_heat_cross_climate", "v6_cooling_lookahead_ab",
        )
    }
    reports = {key: json.loads((path / "comparison.json").read_text(encoding="utf-8")) for key, path in folders.items()}
    for name, report in reports.items():
        if report["notebook_sha256"] != digest or report["steps_per_episode" if name == "notebook_v6_vs_v3" else "steps"] != HOLDOUT_STEPS:
            raise ValueError(f"Incompatible V6 report in {name}")
        if name.startswith("v6_early_heat") and (
            report["early_minutes"], report["risk_shortfall_K"], report["min_expected_gain_K"]
        ) != (EARLY_MINUTES, RISK_SHORTFALL_K, MIN_EXPECTED_GAIN_K):
            raise ValueError(f"Incompatible early heat settings in {name}")
        if name == "v6_cooling_lookahead_ab" and report["forecast_steps"] != FORECAST_STEPS:
            raise ValueError(f"Incompatible cooling forecast in {name}")

    existing = {}
    for scenario in SCENARIOS:
        if scenario in reports["notebook_v6_vs_v3"]["scenarios"]:
            existing[scenario, "v6"] = folders["notebook_v6_vs_v3"] / scenario / "notebook_v6"
        else:
            existing[scenario, "v6"] = folders["v6_early_heat_cross_climate"] / scenario / "v6"
        for name in ("v6_early_heat_ab", "v6_early_heat_cross_climate"):
            if scenario in reports[name]["scenarios"]:
                existing[scenario, "early_risk"] = folders[name] / scenario / "early_risk"
        if scenario in reports["v6_cooling_lookahead_ab"]["scenarios"]:
            existing[scenario, "cooling_lookahead"] = folders["v6_cooling_lookahead_ab"] / scenario / "cooling_lookahead"
    return existing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    output = root / "v6_combined_climate_ab"
    existing = saved_runs(root, digest)
    needed = [(s, label) for s in SCENARIOS for label in LABELS if (s, label) not in existing]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run, source, settings, s, label, output): (s, label) for s, label in needed}
        for job in as_completed(jobs):
            s, label = jobs[job]
            results[s, label] = job.result()
            print(f"{s} {label}: {results[s, label][0]['score']:.9f} {results[s, label][2]}", flush=True)

    report = {"steps": HOLDOUT_STEPS, "notebook_sha256": digest, "scenarios": {}}
    for s in SCENARIOS:
        _, keys, _ = results[s, "combined"]
        rows = {}
        for label in LABELS:
            key = s, label
            if key in existing:
                rows[label] = {"metrics": baseline(existing[key], keys), "saved_run": str(existing[key])}
            else:
                metrics, candidate_keys, diagnostics = results[key]
                if candidate_keys != keys:
                    raise ValueError(f"Timestamps or occupancy do not match for {s} {label}")
                rows[label] = {"metrics": metrics, "diagnostics": diagnostics}
        report["scenarios"][s] = rows
    report["aggregate"] = {
        label: {
            metric: math.fsum(rows[label]["metrics"][metric] for rows in report["scenarios"].values())
            / (len(SCENARIOS) if metric == "score" else 1)
            for metric in METRICS
        }
        for label in LABELS
    }
    write_json(output / "comparison.json", report)


if __name__ == "__main__":
    main()
