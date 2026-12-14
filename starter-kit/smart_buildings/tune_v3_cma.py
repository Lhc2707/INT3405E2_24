"""Run a bounded CMA-ES pilot for V3, then evaluate on a separate building."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluate import (
    DEFAULT_SCENARIOS_DIR,
    SimulationTracker,
    create_building_meta_data,
    load_hybrid_environment,
    run_policy,
    save_data,
)
from my_policy import OptimizedHeatBalancePolicy


TUNING = (
    "building_train_1/fairbanks_1",
    "building_train_1/phoenix_5",
    "building_train_7/singapore_6",
)
HOLDOUT = (
    "building_train_8/fairbanks_8",
    "building_train_8/phoenix_4",
    "building_train_8/singapore_7",
)
TUNING_STEPS = 3 * 288
HOLDOUT_STEPS = 30 * 288
SEED = 42
POPULATION = 6
GENERATIONS = 2
PARAMETER_SPANS = {
    "ELECTRIC_WEIGHT": 0.8,
    "COMFORT_W_PER_K": 13000.0,
    "MAX_MARGIN": 0.17,
    "LEAD_BASE_HOURS": 0.18,
    "LEAD_HOURS_PER_K": 0.07,
}
METRICS = (
    "score",
    "electricity_usd",
    "weighted_comfort_penalty",
    "weighted_energy_penalty",
    "weighted_carbon_penalty",
    "natural_gas_usd",
)


def decode(vector):
    return {
        name: getattr(OptimizedHeatBalancePolicy, name) + float(value) * span
        for (name, span), value in zip(PARAMETER_SPANS.items(), vector, strict=True)
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def rollout(scenario, params, steps, output=None, label=None, *, policy_class=OptimizedHeatBalancePolicy):
    folder = DEFAULT_SCENARIOS_DIR / scenario
    env = load_hybrid_environment(folder / "config.gin")
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    policy = policy_class(create_building_meta_data(env, folder), env.action_spec())
    for name, value in params.items():
        setattr(policy, name, value)

    if label:
        get_action = policy.get_action

        def report_progress(obs):
            action = get_action(obs)
            if policy.k % 2160 == 0:
                print(f"{scenario} {label}: {policy.k}/{steps}", flush=True)
            return action

        policy.get_action = report_progress

    result = run_policy(env, tracker, policy, steps)
    guarded = policy.stats.get("guarded_steps", 0)
    if guarded or result["num_steps"] != steps or len(tracker.reward_components) != steps:
        raise RuntimeError(f"{scenario} ran {result['num_steps']}/{steps} steps, {guarded} guarded")

    def component(name):
        return math.fsum(row[name] for row in tracker.reward_components)

    metrics = {
        "score": abs(result["mean_reward"]),
        "electricity_usd": component("electricity_energy_cost"),
        "weighted_comfort_penalty": -tracker.productivity_weight * component("normalized_productivity_regret"),
        "weighted_energy_penalty": tracker.energy_weight * component("normalized_energy_cost"),
        "weighted_carbon_penalty": tracker.carbon_weight * component("normalized_carbon_emission"),
        "natural_gas_usd": component("natural_gas_energy_cost"),
    }
    loss = sum(metrics[name] for name in ("weighted_comfort_penalty", "weighted_energy_penalty", "weighted_carbon_penalty"))
    if not math.isclose(metrics["score"], loss / steps, abs_tol=1e-8):
        raise RuntimeError(f"{scenario} score does not match the reward components")

    if output is not None:
        save_data(tracker, output / scenario, label)
        time_and_occupancy = [(ts.isoformat(), occupancy) for ts, occupancy in zip(
            tracker.timestamps, tracker.occupancy, strict=True,
        )]
        return metrics, time_and_occupancy
    return metrics


def search(pool, output):
    import cma

    baseline_jobs = [pool.submit(rollout, scenario, {}, TUNING_STEPS) for scenario in TUNING]
    es = cma.CMAEvolutionStrategy(
        [0.0] * len(PARAMETER_SPANS), 0.42,
        {"bounds": [-1.0, 1.0], "seed": SEED, "popsize": POPULATION, "verbose": -9},
    )
    report = {
        "optimizer": f"pycma {cma.__version__}",
        "seed": SEED,
        "tuning_steps": TUNING_STEPS,
        "tuning_scenarios": TUNING,
        "holdout_scenarios": HOLDOUT,
        "v3_parameters": decode([0.0] * len(PARAMETER_SPANS)),
        "parameter_spans": PARAMETER_SPANS,
        "trials": [],
    }
    for generation in range(1, GENERATIONS + 1):
        population = es.ask()
        jobs = []
        for vector in population:
            params = decode(vector)
            jobs.append((params, [pool.submit(rollout, scenario, params, TUNING_STEPS) for scenario in TUNING]))
        report["v3_tuning"] = dict(zip(TUNING, (job.result() for job in baseline_jobs), strict=True))
        scores = []
        for index, (params, trial_jobs) in enumerate(jobs, start=1):
            scenarios = dict(zip(TUNING, (job.result() for job in trial_jobs), strict=True))
            score = sum(metrics["score"] for metrics in scenarios.values()) / len(scenarios)
            scores.append(score)
            report["trials"].append({
                "generation": generation, "candidate": index, "parameters": params,
                "score": score, "scenarios": scenarios,
            })
            print(f"CMA-ES generation {generation}, candidate {index}/{POPULATION}: {score:.9f}", flush=True)
        es.tell(population, scores)
        report["winner"] = min(report["trials"], key=lambda trial: trial["score"])
        write_json(output / "search.json", report)

    return report["winner"]["parameters"]


def compare(pool, params, output):
    jobs = {
        scenario: {
            label: pool.submit(rollout, scenario, values, HOLDOUT_STEPS, output, label)
            for label, values in (("v3", {}), ("cma_es_v3", params))
        }
        for scenario in HOLDOUT
    }
    scenarios = {}
    for scenario, pair in jobs.items():
        v3, v3_keys = pair["v3"].result()
        candidate, candidate_keys = pair["cma_es_v3"].result()
        if v3_keys != candidate_keys:
            raise RuntimeError(f"{scenario} timestamps or occupancy differ between policies")
        scenarios[scenario] = {
            "v3": v3,
            "cma_es_v3": candidate,
            "candidate_minus_v3": {metric: candidate[metric] - v3[metric] for metric in METRICS},
        }
    scores = {
        label: sum(scenario[label]["score"] for scenario in scenarios.values()) / len(scenarios)
        for label in ("v3", "cma_es_v3")
    }
    write_json(output / "comparison.json", {
        "steps_per_episode": HOLDOUT_STEPS,
        "parameters": params,
        "scenarios": scenarios,
        "mean_score": scores,
        "mean_score_change_pct": 100 * (scores["cma_es_v3"] / scores["v3"] - 1),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--results-dir", type=Path, default=Path("smart_buildings/results/cma_es"))
    parser.add_argument("--compare-only", action="store_true", help="Use the winner in search.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.compare_only:
            params = json.loads((args.results_dir / "search.json").read_text(encoding="utf-8"))["winner"]["parameters"]
        else:
            params = search(pool, args.results_dir)
        print(f"Frozen parameters: {params}", flush=True)
        compare(pool, params, args.results_dir)


if __name__ == "__main__":
    main()
