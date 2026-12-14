"""Measure the effect of each CMA-ES parameter in isolation on V3."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tune_v3_cma import HOLDOUT, HOLDOUT_STEPS, METRICS, PARAMETER_SPANS, rollout, write_json
from my_policy import OptimizedHeatBalancePolicy


def evaluate_one(scenario, name, value, baseline, prior_results, output):
    metrics, keys = rollout(scenario, {name: value}, HOLDOUT_STEPS, output, name.lower())
    baseline_path = prior_results / scenario / "v3" / "reward_components.csv"
    with baseline_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    baseline_keys = [(row["timestamp"], float(row["total_occupancy"])) for row in rows]
    # The prior A/B already reran the original policy on these scenarios.
    baseline_score = abs(math.fsum(float(row["agent_reward"]) for row in rows) / HOLDOUT_STEPS)
    if keys != baseline_keys or not math.isclose(baseline_score, baseline["score"], abs_tol=1e-12):
        raise RuntimeError(f"Baseline logs do not match {scenario}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cma-results", type=Path, default=Path("smart_buildings/results/cma_es"))
    args = parser.parse_args()
    prior_results = args.cma_results
    output = prior_results / "ablation"
    search = json.loads((prior_results / "search.json").read_text(encoding="utf-8"))
    comparison = json.loads((prior_results / "comparison.json").read_text(encoding="utf-8"))
    winner = search["winner"]["parameters"]
    if (comparison["steps_per_episode"] != HOLDOUT_STEPS
        or comparison["parameters"] != winner
        or set(comparison["scenarios"]) != set(HOLDOUT)
        or set(winner) != set(PARAMETER_SPANS)
        or any(search["v3_parameters"][name] != getattr(OptimizedHeatBalancePolicy, name) for name in winner)
    ):
        raise ValueError("Saved CMA-ES results do not match the current V3 experiment")

    baseline = {scenario: comparison["scenarios"][scenario]["v3"] for scenario in HOLDOUT}
    report = {"steps_per_episode": HOLDOUT_STEPS, "baseline": baseline, "parameters": {}}
    for name, value in winner.items():
        report["parameters"][name] = {
            "v3_value": search["v3_parameters"][name], "cma_value": value, "scenarios": {},
        }

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(evaluate_one, scenario, name, value, baseline[scenario], prior_results, output): (name, scenario)
            for name, value in winner.items() for scenario in HOLDOUT
        }
        for job in as_completed(jobs):
            name, scenario = jobs[job]
            metrics = job.result()
            report["parameters"][name]["scenarios"][scenario] = {
                "metrics": metrics,
                "delta_vs_v3": {metric: metrics[metric] - baseline[scenario][metric] for metric in METRICS},
            }
            write_json(output / "comparison.json", report)
            print(f"{name} {scenario} completed", flush=True)

    for parameter in report["parameters"].values():
        deltas = [scenario["delta_vs_v3"] for scenario in parameter["scenarios"].values()]
        parameter["mean_score_delta"] = math.fsum(delta["score"] for delta in deltas) / len(HOLDOUT)
        parameter["mean_absolute_score_delta"] = math.fsum(abs(delta["score"]) for delta in deltas) / len(HOLDOUT)
        parameter["total_electricity_usd_delta"] = math.fsum(delta["electricity_usd"] for delta in deltas)
        parameter["total_comfort_penalty_delta"] = math.fsum(delta["weighted_comfort_penalty"] for delta in deltas)
    write_json(output / "comparison.json", report)


if __name__ == "__main__":
    main()
