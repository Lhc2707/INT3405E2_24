"""Evaluate the V6 notebook's submitted policy against the saved V3 rollouts."""

import argparse
import ast
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from refine_v3 import HOLDOUT
from tune_v3_cma import HOLDOUT_STEPS, METRICS, rollout, write_json


def read_policy(notebook_path):
    blob = notebook_path.read_bytes()
    notebook = json.loads(blob.decode("utf-8-sig"))
    policy_source, submission_source = ("".join(cell["source"]) for cell in notebook["cells"])
    calls = [
        node for node in ast.walk(ast.parse(submission_source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "BreakthroughV4Policy"
        and node.func.attr == "__init__"
    ]
    if len(calls) != 1:
        raise ValueError("Cannot identify V6's submitted policy settings")
    settings = {kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords}
    if set(settings) != {"enable_gen_fix", "enable_pump_boiler_u", "enable_precool", "enable_occ_gating"}:
        raise ValueError("Unexpected V6 submission settings")
    return policy_source, settings, hashlib.sha256(blob).hexdigest()


def measure(scenario, source, settings, output):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    base_class = namespace["BreakthroughV4Policy"]

    def policy_class(metadata, action_spec):
        return base_class(metadata, action_spec, **settings)

    return rollout(
        scenario, {}, HOLDOUT_STEPS, output, "notebook_v6", policy_class=policy_class,
    )


def baseline(folder, actual_keys):
    with (folder / "reward_components.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    keys = [(row["timestamp"], float(row["total_occupancy"])) for row in rows]
    if len(rows) != HOLDOUT_STEPS or keys != actual_keys:
        raise ValueError(f"V3 and V6 timestamps or occupancy do not match in {folder}")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))

    def total(name):
        return math.fsum(float(row[name]) for row in rows)

    score = abs(total("agent_reward") / len(rows))
    if not math.isclose(score, abs(summary["avg_reward"]), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"V3 rewards do not match the saved summary in {folder}")
    return {
        "score": score,
        "electricity_usd": total("electricity_energy_cost"),
        "weighted_comfort_penalty": -summary["productivity_weight"] * total("normalized_productivity_regret"),
        "weighted_energy_penalty": summary["energy_weight"] * total("normalized_energy_cost"),
        "weighted_carbon_penalty": summary["carbon_weight"] * total("normalized_carbon_emission"),
        "natural_gas_usd": total("natural_gas_energy_cost"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    notebook = args.notebook.resolve(strict=True)
    source, settings, digest = read_policy(notebook)
    results = Path("smart_buildings/results")
    output = results / "notebook_v6_vs_v3"
    report = {
        "notebook": str(notebook), "notebook_sha256": digest,
        "submitted_settings": settings, "steps_per_episode": HOLDOUT_STEPS, "scenarios": {},
    }
    print(f"V6 submission settings: {settings}", flush=True)
    with ProcessPoolExecutor(max_workers=len(HOLDOUT)) as pool:
        jobs = {pool.submit(measure, scenario, source, settings, output): scenario for scenario in HOLDOUT}
        for job in as_completed(jobs):
            scenario = jobs[job]
            v6, keys = job.result()
            v3 = baseline(results / scenario / "optimized_heat_balance_dispatch", keys)
            report["scenarios"][scenario] = {
                "v3": v3,
                "v6": v6,
                "delta_vs_v3": {metric: v6[metric] - v3[metric] for metric in METRICS},
            }
            write_json(output / "comparison.json", report)
            print(f"{scenario}: V3 {v3['score']:.9f}, V6 {v6['score']:.9f}", flush=True)

    report["mean_score"] = {
        label: math.fsum(scenario[label]["score"] for scenario in report["scenarios"].values()) / len(HOLDOUT)
        for label in ("v3", "v6")
    }
    scores = report["mean_score"]
    report["score_change_pct"] = 100 * (scores["v6"] / scores["v3"] - 1)
    write_json(output / "comparison.json", report)


if __name__ == "__main__":
    main()
