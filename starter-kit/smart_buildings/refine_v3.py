"""Search V3's sensitive parameters and compare with an embedded Hybrid notebook."""

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tune_v3_cma import HOLDOUT_STEPS, METRICS, rollout, write_json


TUNING = (
    "building_train_1/fairbanks_1",
    "building_train_7/denver_5",
    "building_train_1/phoenix_5",
)
HOLDOUT = tuple(
    f"building_train_8/{weather}"
    for weather in ("atlanta_1", "denver_6", "fairbanks_8", "phoenix_4", "singapore_7")
)
TUNING_STEPS = 5 * 288
TRIALS = {
    "short_lead": {"LEAD_BASE_HOURS": 0.020322018487606924},
    "mid_lead": {"LEAD_BASE_HOURS": 0.10},
    "short_lead_soft_comfort": {"LEAD_BASE_HOURS": 0.020322018487606924, "COMFORT_W_PER_K": 26000.0},
    "short_lead_strong_comfort": {"LEAD_BASE_HOURS": 0.020322018487606924, "COMFORT_W_PER_K": 34000.0},
    "short_lead_mid_slope": {"LEAD_BASE_HOURS": 0.020322018487606924, "LEAD_HOURS_PER_K": 0.075},
    "mid_lead_mid_slope": {"LEAD_BASE_HOURS": 0.10, "LEAD_HOURS_PER_K": 0.075},
}


def hybrid_rollout(scenario, notebook_path, output):
    raw = notebook_path.read_bytes()
    notebook = json.loads(raw.decode("utf-8-sig"))
    namespace = {"__name__": "__hybrid_notebook__"}
    # These cells contain the policy and embedded weights. The gateway cell
    # is deliberately outside the local simulator entry point.
    for index in (1, 2):
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, f"{notebook_path.name}:cell{index}", "exec"), namespace)
    metrics, _ = rollout(
        scenario, {}, HOLDOUT_STEPS, output, "hybrid_notebook",
        policy_class=namespace["HybridHeatBalancePolicy"],
    )
    return {"metrics": metrics, "notebook_sha256": hashlib.sha256(raw).hexdigest()}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def timeline(path):
    return [(row["timestamp"], row["total_occupancy"]) for row in read_rows(path)]


def prior_v3_score(results, scenario):
    rows = read_rows(results / scenario / "optimized_heat_balance_dispatch" / "reward_components.csv")
    if len(rows) != HOLDOUT_STEPS:
        raise ValueError(f"Missing full V3 rollout for {scenario}")
    return abs(math.fsum(float(row["agent_reward"]) for row in rows[:TUNING_STEPS]) / TUNING_STEPS)


def mean_score(metrics):
    return math.fsum(result["score"] for result in metrics.values()) / len(metrics)


def tune(pool, results, output):
    trials = {label: {"parameters": params, "scenarios": {}} for label, params in TRIALS.items()}
    jobs = {
        pool.submit(rollout, scenario, params, TUNING_STEPS): (label, scenario)
        for label, params in TRIALS.items() for scenario in TUNING
    }
    for job in as_completed(jobs):
        label, scenario = jobs[job]
        metrics = job.result()
        trials[label]["scenarios"][scenario] = metrics
        print(f"Tuning {label} on {scenario}: {metrics['score']:.9f}", flush=True)
    for trial in trials.values():
        trial["score"] = mean_score(trial["scenarios"])
    winner = min(trials, key=lambda label: trials[label]["score"])
    v3 = {scenario: {"score": prior_v3_score(results, scenario)} for scenario in TUNING}
    report = {
        "steps_per_tuning_episode": TUNING_STEPS,
        "v3": {"score": mean_score(v3), "scenarios": v3},
        "trials": trials,
        "winner": winner,
        "parameters": trials[winner]["parameters"],
    }
    write_json(output / "search.json", report)
    print(f"Frozen parameters: {winner} {report['parameters']}", flush=True)
    return report


def compare(tuned, hybrid, search, output, notebook):
    scenarios = {}
    for scenario in HOLDOUT:
        folder = output / scenario
        tuned_report = folder / "refined_v3" / "reward_components.csv"
        hybrid_report = folder / "hybrid_notebook" / "reward_components.csv"
        if timeline(tuned_report) != timeline(hybrid_report):
            raise ValueError(f"Timestamp or occupancy mismatch for {scenario}")
        scenarios[scenario] = {
            "refined_v3": tuned[scenario],
            "hybrid_notebook": hybrid[scenario]["metrics"],
            "delta_vs_hybrid": {
                metric: tuned[scenario][metric] - hybrid[scenario]["metrics"][metric]
                for metric in METRICS
            },
        }
    scores = {label: mean_score({s: pair[label] for s, pair in scenarios.items()})
              for label in ("refined_v3", "hybrid_notebook")}
    hashes = {entry["notebook_sha256"] for entry in hybrid.values()}
    if len(hashes) != 1:
        raise ValueError("Hybrid notebook changed during the comparison")
    write_json(output / "comparison.json", {
        "steps_per_episode": HOLDOUT_STEPS,
        "hybrid_notebook": str(notebook),
        "notebook_sha256": hashes.pop(),
        "winner": search["winner"],
        "parameters": search["parameters"],
        "scenarios": scenarios,
        "mean_score": scores,
        "score_change_pct": 100 * (scores["refined_v3"] / scores["hybrid_notebook"] - 1),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    notebook = args.notebook.resolve(strict=True)
    results = Path("smart_buildings/results")
    output = results / "refined_v3_hybrid_ab"
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        hybrid_jobs = {s: pool.submit(hybrid_rollout, s, notebook, output) for s in HOLDOUT}
        search = tune(pool, results, output)
        tuned_jobs = {s: pool.submit(rollout, s, search["parameters"], HOLDOUT_STEPS, output, "refined_v3")
                      for s in HOLDOUT}
        tuned = {s: job.result()[0] for s, job in tuned_jobs.items()}
        hybrid = {s: job.result() for s, job in hybrid_jobs.items()}
    compare(tuned, hybrid, search, output, notebook)


if __name__ == "__main__":
    main()
