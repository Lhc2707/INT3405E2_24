"""Full-month factorial warm-up experiment on two Fairbanks buildings."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from evaluate_notebook_v6 import baseline, read_policy
from tune_v3_cma import HOLDOUT_STEPS, METRICS, rollout, write_json
from v6_zone_recovery import make_recovery_policy


SCENARIOS = ("building_train_8/fairbanks_8", "building_train_1/fairbanks_1")
VARIANTS = {
    "adaptive_rate": {"learn_rate": True},
    "staged_zones": {"stage_zones": True},
    "combined": {"learn_rate": True, "stage_zones": True},
}


def measure(source, settings, scenario, label, output):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = namespace["BreakthroughV4Policy"]
    if label != "v6":
        cls = make_recovery_policy(cls, **VARIANTS[label])
    policy = None

    def make_policy(metadata, action_spec):
        nonlocal policy
        policy = cls(metadata, action_spec, **settings)
        return policy

    metrics, timeline = rollout(scenario, {}, HOLDOUT_STEPS, output, label, policy_class=make_policy)
    diagnostics = getattr(policy, "recovery_stats", {})
    if label != "v6":
        diagnostics = {
            **diagnostics,
            "zones_with_rate_samples": int((policy.recovery_samples > 0).sum()),
            "rate_ratio_min": float(policy.recovery_rate_ratio.min()),
            "rate_ratio_max": float(policy.recovery_rate_ratio.max()),
        }
    return metrics, timeline, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    results = Path("smart_buildings/results")
    output = results / "v6_recovery_ab"
    prior = results / "notebook_v6_vs_v3"
    reference = json.loads((prior / "comparison.json").read_text(encoding="utf-8"))
    if reference["notebook_sha256"] != digest:
        raise ValueError("Notebook does not match the saved V6 baseline")
    baseline_dirs = {
        SCENARIOS[0]: prior / SCENARIOS[0] / "notebook_v6",
        SCENARIOS[1]: output / SCENARIOS[1] / "v6",
    }
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(measure, source, settings, SCENARIOS[1], "v6", output): (SCENARIOS[1], "v6")}
        for label in VARIANTS:
            for scenario in SCENARIOS:
                jobs[pool.submit(measure, source, settings, scenario, label, output)] = (scenario, label)
        for job in as_completed(jobs):
            scenario, label = jobs[job]
            completed[(scenario, label)] = job.result()
            print(f"{scenario} {label} score: {completed[(scenario, label)][0]['score']:.9f}", flush=True)

    report = {"steps": HOLDOUT_STEPS, "v6_notebook_sha256": digest, "scenarios": {}}
    for scenario in SCENARIOS:
        entries = {}
        for label in VARIANTS:
            metrics, keys, diagnostics = completed[(scenario, label)]
            v6 = baseline(baseline_dirs[scenario], keys)
            entries[label] = {
                "metrics": metrics,
                "delta_vs_v6": {metric: metrics[metric] - v6[metric] for metric in METRICS},
                "diagnostics": diagnostics,
            }
        report["scenarios"][scenario] = {"v6": v6, "variants": entries}
    report["mean_score"] = {
        label: math.fsum(
            pair["v6"]["score"] if label == "v6" else pair["variants"][label]["metrics"]["score"]
            for pair in report["scenarios"].values()
        ) / len(SCENARIOS)
        for label in ("v6", *VARIANTS)
    }
    write_json(output / "comparison.json", report)


if __name__ == "__main__":
    main()
