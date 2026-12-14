"""Run a factorial V6 ablation, hold out building 8, and export the chosen notebook."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from evaluate_notebook_v6 import HOLDOUT, baseline, read_policy
from tune_v3_cma import HOLDOUT_STEPS, METRICS, rollout, write_json
from v6_physics_modules import make_v6_experiment


TUNING = ("building_train_1/fairbanks_1", "building_train_1/phoenix_5", "building_train_7/singapore_6")
PILOT_STEPS = 4 * 288
VARIANTS = {
    "original": {},
    "cold_jit": {"cold_jit": True},
    "hot_arrival": {"hot_arrival": True},
    "both": {"cold_jit": True, "hot_arrival": True},
}


def diagnose(previous):
    bands = ((0, 6), (6, 8), (8, 12), (12, 19), (19, 24))
    report = {}
    for scenario in HOLDOUT:
        with (previous / scenario / "notebook_v6" / "reward_components.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        hours = [int(row["timestamp"][11:13]) for row in rows]
        report[scenario] = {}
        for start, end in bands:
            subset = [row for row, hour in zip(rows, hours, strict=True) if start <= hour < end]
            report[scenario][f"{start:02d}-{end:02d}"] = {
                "reward_loss": -math.fsum(float(r["agent_reward"]) for r in subset),
                "electricity_usd": math.fsum(float(r["electricity_energy_cost"]) for r in subset),
                "natural_gas_usd": math.fsum(float(r["natural_gas_energy_cost"]) for r in subset),
                "weighted_comfort_penalty": -0.6 * math.fsum(float(r["normalized_productivity_regret"]) for r in subset),
            }
    return report


def measure(source, settings, scenario, variant, steps, output=None):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    base = namespace["BreakthroughV4Policy"]
    cls = make_v6_experiment(base, **VARIANTS[variant]) if variant != "original" else base

    def policy_class(metadata, action_spec):
        return cls(metadata, action_spec, **settings)

    return rollout(
        scenario, {}, steps, output, variant if output else None, policy_class=policy_class,
    )


def mean_score(rows):
    return math.fsum(row["score"] for row in rows.values()) / len(rows)


def export_notebook(original, destination, selected):
    notebook = json.loads(original.read_text(encoding="utf-8-sig"))
    policy_cell, submit_cell = notebook["cells"]
    modules = Path(__file__).with_name("v6_physics_modules.py").read_text(encoding="utf-8")
    policy_source = "".join(policy_cell["source"]).rstrip()
    policy_source += "\n\n" + modules
    policy_source += f"\n\nExperimentPolicy = make_v6_experiment(BreakthroughV4Policy, **{VARIANTS[selected]!r})\n"
    policy_cell["source"] = policy_source.splitlines(keepends=True)
    submit_source = "".join(submit_cell["source"]).replace("BreakthroughV4Policy", "ExperimentPolicy")
    submit_cell["source"] = submit_source.splitlines(keepends=True)
    for cell in (policy_cell, submit_cell):
        compile("".join(cell["source"]), destination.name, "exec")
        cell["execution_count"] = None
        cell["outputs"] = []
        cell["metadata"] = {}
    notebook["metadata"].pop("papermill", None)
    write_json(destination, notebook)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    notebook = args.notebook.resolve(strict=True)
    source, settings, digest = read_policy(notebook)
    results = Path("smart_buildings/results")
    previous = results / "notebook_v6_vs_v3"
    output = results / "v6_physics_experiment"
    reference = json.loads((previous / "comparison.json").read_text(encoding="utf-8"))
    if reference["notebook_sha256"] != digest or reference["submitted_settings"] != settings:
        raise ValueError("Notebook does not match the saved V6 baseline")
    write_json(output / "diagnostics.json", diagnose(previous))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(measure, source, settings, scenario, variant, PILOT_STEPS): (variant, scenario)
            for variant in VARIANTS for scenario in TUNING
        }
        pilot = {variant: {} for variant in VARIANTS}
        for job in as_completed(jobs):
            variant, scenario = jobs[job]
            pilot[variant][scenario] = job.result()
            print(f"Pilot {variant} {scenario}: {pilot[variant][scenario]['score']:.9f}", flush=True)
        pilot_means = {name: mean_score(rows) for name, rows in pilot.items()}
        challenger = min((name for name in VARIANTS if name != "original"), key=pilot_means.get)
        write_json(output / "ablation.json", {
            "steps": PILOT_STEPS, "variants": VARIANTS, "results": pilot,
            "means": pilot_means, "challenger": challenger,
        })
        print(f"Frozen challenger for 30-day validation: {challenger} {pilot_means}", flush=True)

        jobs = {pool.submit(measure, source, settings, scenario, challenger, HOLDOUT_STEPS, output): scenario
                for scenario in HOLDOUT}
        comparison = {}
        for job in as_completed(jobs):
            scenario = jobs[job]
            candidate, keys = job.result()
            original = baseline(previous / scenario / "notebook_v6", keys)
            comparison[scenario] = {
                "original": original, "candidate": candidate,
                "delta": {metric: candidate[metric] - original[metric] for metric in METRICS},
            }
            print(f"Validation {scenario}: {original['score']:.9f} -> {candidate['score']:.9f}", flush=True)

    means = {label: mean_score({scenario: pair[label] for scenario, pair in comparison.items()})
             for label in ("original", "candidate")}
    selected = challenger if means["candidate"] < means["original"] and pilot_means[challenger] < pilot_means["original"] else "original"
    destination = Path("../smart-buildings-v6-physics-ablation.ipynb")
    export_notebook(notebook, destination, selected)
    write_json(output / "comparison.json", {
        "steps": HOLDOUT_STEPS, "challenger": challenger, "selected": selected,
        "baseline_notebook_sha256": digest, "scenarios": comparison, "mean_score": means,
        "score_change_pct": 100 * (means["candidate"] / means["original"] - 1),
        "notebook": str(destination.resolve()),
    })


if __name__ == "__main__":
    main()
