"""Compare V6 and four-step cooling lookahead on Phoenix and Singapore."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

from evaluate_notebook_v6 import baseline, read_policy
from smart_buildings.smart_control.utils.conversion_utils import is_work_day
from tune_v3_cma import HOLDOUT_STEPS, rollout, write_json
from v6_cooling_lookahead import FORECAST_STEPS, make_cooling_lookahead_policy


SCENARIOS = ("building_train_8/phoenix_4", "building_train_8/singapore_7")


def run(source, settings, scenario, output):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = make_cooling_lookahead_policy(namespace["BreakthroughV4Policy"])
    policy = None

    def build(metadata, action_spec):
        nonlocal policy
        policy = cls(metadata, action_spec, **settings)
        return policy

    metrics, keys = rollout(scenario, {}, HOLDOUT_STEPS, output, "cooling_lookahead", policy_class=build)
    return metrics, keys, {
        "cooling_searches": policy.cooling_checked,
        "reranked_searches": policy.cooling_changed,
        "buffer_selected": policy.cooling_buffer_selected,
    }


def peak_metrics(folder):
    with (folder / "reward_components.csv").open(newline="", encoding="utf-8") as file:
        rows = []
        for row in csv.DictReader(file):
            start = datetime.fromisoformat(row["timestamp"]) - timedelta(minutes=5)
            if 12 <= start.hour < 19 and is_work_day(start):
                rows.append(row)
    return {
        "steps": len(rows),
        "score": -math.fsum(float(x["agent_reward"]) for x in rows) / len(rows),
        "electricity_usd": math.fsum(float(x["electricity_energy_cost"]) for x in rows),
        "weighted_comfort_penalty": -0.6 * math.fsum(float(x["normalized_productivity_regret"]) for x in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    controls = root / "notebook_v6_vs_v3"
    if json.loads((controls / "comparison.json").read_text(encoding="utf-8"))["notebook_sha256"] != digest:
        raise ValueError("Notebook differs from the saved V6 controls")
    output = root / "v6_cooling_lookahead_ab"
    report = {"steps": HOLDOUT_STEPS, "forecast_steps": FORECAST_STEPS, "notebook_sha256": digest, "scenarios": {}}
    with ProcessPoolExecutor(max_workers=len(SCENARIOS)) as pool:
        jobs = {pool.submit(run, source, settings, scenario, output): scenario for scenario in SCENARIOS}
        for job in as_completed(jobs):
            scenario = jobs[job]
            monthly, keys, diagnostics = job.result()
            reference = controls / scenario / "notebook_v6"
            v6 = baseline(reference, keys)
            peak_v6 = peak_metrics(reference)
            peak_candidate = peak_metrics(output / scenario / "cooling_lookahead")
            if peak_candidate["steps"] != peak_v6["steps"]:
                raise ValueError(f"Peak windows do not match for {scenario}")
            report["scenarios"][scenario] = {
                "monthly": {"v6": v6, "lookahead": monthly},
                "peak_weekdays_12_19": {"v6": peak_v6, "lookahead": peak_candidate},
                "search_diagnostics": diagnostics,
            }
            write_json(output / "comparison.json", report)
            print(f"{scenario}: V6 {v6['score']:.9f}, lookahead {monthly['score']:.9f}; {diagnostics}", flush=True)


if __name__ == "__main__":
    main()
