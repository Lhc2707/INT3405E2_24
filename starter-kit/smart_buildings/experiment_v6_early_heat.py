"""Benchmark fixed and risk-based early heating across local scenarios."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from evaluate_notebook_v6 import baseline, read_policy
from experiment_v6_recovery import SCENARIOS
from experiment_v6_start_or_wait import schedule_difference
from retrain_v6_mlp import morning_comfort
from tune_v3_cma import HOLDOUT_STEPS, rollout, write_json
from v6_early_heat import EARLY_MINUTES, MIN_EXPECTED_GAIN_K, RISK_SHORTFALL_K, make_early_heat_policy


VARIANTS = {"early_fixed": False, "early_risk": True}
CROSS_CLIMATE = (
    "building_train_4/denver_2",
    "building_train_8/atlanta_1",
    "building_train_7/phoenix_3",
    "building_train_7/singapore_6",
)


def run(source, settings, scenario, label, output):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = namespace["BreakthroughV4Policy"]
    if label in VARIANTS:
        cls = make_early_heat_policy(cls, risk_only=VARIANTS[label])
    policy = None

    def build(metadata, action_spec):
        nonlocal policy
        policy = cls(metadata, action_spec, **settings)
        return policy

    metrics, keys = rollout(scenario, {}, HOLDOUT_STEPS, output, label, policy_class=build)
    return metrics, keys, getattr(policy, "early_heat_decisions", [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--cross-climate", action="store_true", help="Use four scenarios outside Fairbanks")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    v6 = root / "notebook_v6_vs_v3"
    recovery = root / "v6_recovery_ab"
    if (
        json.loads((v6 / "comparison.json").read_text(encoding="utf-8"))["notebook_sha256"] != digest
        or json.loads((recovery / "comparison.json").read_text(encoding="utf-8"))["v6_notebook_sha256"] != digest
    ):
        raise ValueError("Notebook differs from the saved V6 controls")
    refs = {
        SCENARIOS[0]: v6 / SCENARIOS[0] / "notebook_v6",
        SCENARIOS[1]: recovery / SCENARIOS[1] / "v6",
    }
    selected = CROSS_CLIMATE if args.cross_climate else SCENARIOS
    output = root / ("v6_early_heat_cross_climate" if args.cross_climate else "v6_early_heat_ab")
    v6_saved = json.loads((v6 / "comparison.json").read_text(encoding="utf-8"))["scenarios"]
    refs.update({scenario: v6 / scenario / "notebook_v6" for scenario in selected if scenario in v6_saved})
    fresh_controls = {scenario for scenario in selected if scenario not in refs}
    refs.update({scenario: output / scenario / "v6" for scenario in fresh_controls})
    pending = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for scenario in selected:
            labels = ("v6", *VARIANTS) if scenario in fresh_controls else VARIANTS
            for label in labels:
                jobs[pool.submit(run, source, settings, scenario, label, output)] = scenario, label
        for job in as_completed(jobs):
            scenario, label = jobs[job]
            pending[scenario, label] = job.result()
            print(f"{scenario} {label}: score={pending[scenario, label][0]['score']:.9f}", flush=True)

    scenarios = {scenario: {} for scenario in selected}
    for scenario in selected:
        for label in VARIANTS:
            metrics, keys, decisions = pending[scenario, label]
            v6_metrics = baseline(refs[scenario], keys)
            v6_metrics["weighted_comfort_penalty_06_08"] = morning_comfort(refs[scenario])
            folder = output / scenario / label
            metrics["weighted_comfort_penalty_06_08"] = morning_comfort(folder)
            changed = schedule_difference(refs[scenario], folder)
            scenarios[scenario]["v6"] = {"metrics": v6_metrics}
            scenarios[scenario][label] = {
                "metrics": metrics, "decisions": decisions, "different_first_ahu_starts_before_06": changed,
            }
            print(f"{scenario} {label}: score={metrics['score']:.9f}, "
                  f"{sum(d['advance'] for d in decisions)} advances among {len(decisions)} checks, "
                  f"{len(changed)} changed starts", flush=True)
    mean_score = {label: math.fsum(data[label]["metrics"]["score"] for data in scenarios.values()) / len(scenarios)
                  for label in ("v6", *VARIANTS)}
    write_json(output / "comparison.json", {
        "steps": HOLDOUT_STEPS, "notebook_sha256": digest, "early_minutes": EARLY_MINUTES,
        "risk_shortfall_K": RISK_SHORTFALL_K, "min_expected_gain_K": MIN_EXPECTED_GAIN_K,
        "mean_score": mean_score, "scenarios": scenarios, "fresh_v6_controls": sorted(fresh_controls),
    })


if __name__ == "__main__":
    main()
