"""Compare the submitted V8 policy with the validated combined V6 policy."""

import argparse
import ast
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from evaluate_notebook_v6 import baseline
from experiment_v6_combined_climate import METRICS, SCENARIOS
from tune_v3_cma import HOLDOUT_STEPS, rollout, write_json


def read_submission(path):
    contents = path.read_bytes()
    cells = json.loads(contents.decode("utf-8-sig"))["cells"]
    v6, v8, submit = ("".join(cell["source"]) for cell in cells)
    calls = [
        node for node in ast.walk(ast.parse(submit))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "BreakthroughV7Policy.__init__"
    ]
    if len(calls) != 1:
        raise ValueError("Cannot identify the submitted V8 policy settings")
    settings = {kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords}
    return (v6, v8), settings, hashlib.sha256(contents).hexdigest()


def run(scenario, sources, settings, output):
    namespace = {"__name__": "__v8_notebook__"}
    for index, source in enumerate(sources):
        exec(compile(source, f"new-version-8.ipynb:cell{index}", "exec"), namespace)
    cls = namespace["BreakthroughV7Policy"]

    def build(metadata, action_spec):
        return cls(metadata, action_spec, **settings)

    return rollout(scenario, {}, HOLDOUT_STEPS, output, "v8", policy_class=build)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    sources, settings, digest = read_submission(args.notebook)
    root = Path("smart_buildings/results")
    control = root / "v6_combined_climate_ab"
    output = root / "v8_vs_v6_combined"
    prior = json.loads((control / "comparison.json").read_text(encoding="utf-8"))
    if prior["steps"] != HOLDOUT_STEPS or set(prior["scenarios"]) != set(SCENARIOS):
        raise ValueError("Incomplete 30-day V6 combined controls")
    report = {
        "steps": HOLDOUT_STEPS, "v8_notebook_sha256": digest, "v8_settings": settings,
        "v6_combined_base_notebook_sha256": prior["notebook_sha256"], "scenarios": {},
    }
    with ProcessPoolExecutor(max_workers=len(SCENARIOS)) as pool:
        jobs = {pool.submit(run, scenario, sources, settings, output): scenario for scenario in SCENARIOS}
        for job in as_completed(jobs):
            scenario = jobs[job]
            v8, keys = job.result()
            v6 = baseline(control / scenario / "combined", keys)
            if not math.isclose(v6["score"], prior["scenarios"][scenario]["combined"]["metrics"]["score"], abs_tol=1e-12):
                raise ValueError(f"Saved V6 score does not match the prior comparison for {scenario}")
            report["scenarios"][scenario] = {
                "v6_combined": v6, "v8": v8, "v8_minus_v6_combined": {k: v8[k] - v6[k] for k in METRICS},
            }
            write_json(output / "comparison.json", report)
            print(f"{scenario}: V6 combined {v6['score']:.9f}, V8 {v8['score']:.9f}", flush=True)
    report["aggregate"] = {
        label: {
            k: math.fsum(pair[label][k] for pair in report["scenarios"].values()) / (len(SCENARIOS) if k == "score" else 1)
            for k in METRICS
        }
        for label in ("v6_combined", "v8")
    }
    write_json(output / "comparison.json", report)


if __name__ == "__main__":
    main()
