"""Compare the two versions of the V6 start-or-wait scheduler on Fairbanks."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from evaluate_notebook_v6 import baseline, read_policy
from experiment_v6_recovery import SCENARIOS
from retrain_v6_mlp import morning_comfort
from tune_v3_cma import HOLDOUT_STEPS, rollout, write_json
from v6_start_or_wait import make_start_or_wait


def run(source, settings, scenario, label, directory, weights):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = make_start_or_wait(namespace["BreakthroughV4Policy"], weights=weights)
    policy = None

    def build(metadata, action_spec):
        nonlocal policy
        policy = cls(metadata, action_spec, **settings)
        return policy

    metrics, keys = rollout(scenario, {}, HOLDOUT_STEPS, directory, label, policy_class=build)
    return metrics, keys, policy.start_decisions


def first_ahu_starts(folder):
    starts = {}
    with (folder / "ahu_log.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            ts = datetime.fromisoformat(row["timestamp"])
            if ts.hour < 6 and any(
                float(value) > 0.0 for key, value in row.items() if key.startswith("ahu_run_cmds_")
            ):
                starts.setdefault(ts.date().isoformat(), ts.isoformat())
    return starts


def schedule_difference(reference, candidate):
    old, new = first_ahu_starts(reference), first_ahu_starts(candidate)
    return {day: {"v6": old.get(day), "candidate": new.get(day)}
            for day in sorted(old.keys() | new.keys()) if old.get(day) != new.get(day)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    recovery = root / "v6_recovery_ab"
    mlp = root / "v6_mlp_fairbanks"
    output = root / "v6_start_or_wait_ab"
    validation = json.loads((mlp / "comparison.json").read_text(encoding="utf-8"))
    if validation["notebook_sha256"] != digest:
        raise ValueError("Notebook does not match the saved MLP experiment")
    with np.load(mlp / "weights.npz", allow_pickle=False) as file:
        weights = dict(file)
    control_paths = {
        SCENARIOS[0]: root / "notebook_v6_vs_v3" / SCENARIOS[0] / "notebook_v6",
        SCENARIOS[1]: recovery / SCENARIOS[1] / "v6",
    }
    variants = {"physics_selector": None, "mlp_selector": weights}
    scenarios = {scenario: {} for scenario in SCENARIOS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(run, source, settings, s, name, output, params): (s, name)
                for s in SCENARIOS for name, params in variants.items()}
        for job in as_completed(jobs):
            scenario, label = jobs[job]
            metrics, keys, decisions = job.result()
            control = control_paths[scenario]
            run_folder = output / scenario / label
            v6 = baseline(control, keys)
            v6["weighted_comfort_penalty_06_08"] = morning_comfort(control)
            metrics["weighted_comfort_penalty_06_08"] = morning_comfort(run_folder)
            changes = schedule_difference(control, run_folder)
            scenarios[scenario]["v6"] = {"metrics": v6}
            scenarios[scenario][label] = {
                "metrics": metrics, "decisions": decisions, "different_first_ahu_starts_before_06": changes,
            }
            print(
                f"{scenario} {label}: {metrics['score']:.9f}; {len(decisions)} comparisons, "
                f"{sum(item['deferred'] for item in decisions)} deferrals, {len(changes)} changed starts",
                flush=True,
            )
            write_json(output / "progress.json", scenarios)
    means = {label: math.fsum(s[label]["metrics"]["score"] for s in scenarios.values()) / len(SCENARIOS)
             for label in ("v6", *variants)}
    write_json(output / "comparison.json", {
        "steps": HOLDOUT_STEPS, "notebook_sha256": digest, "mean_score": means, "scenarios": scenarios,
    })


if __name__ == "__main__":
    main()
