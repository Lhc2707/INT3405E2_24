"""Collect fresh V6 trajectories, retrain the V3 MLP, and evaluate held-out Fairbanks."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evaluate_notebook_v6 import baseline, read_policy
from experiment_v6_recovery import SCENARIOS
from tune_v3_cma import HOLDOUT_STEPS, rollout, write_json
from v6_residual_mlp import CORRECTION_BLEND, FEATURE_NAMES, MAX_CORRECTION_K, make_residual_policy, predict


TRAIN = ("building_train_2/fairbanks_2", "building_train_7/atlanta_8")
VALIDATION = "building_train_4/denver_2"
COLLECT_STEPS = 7 * 288


def run(scenario, source, settings, steps, output=None, weights=None):
    namespace = {"__name__": "__v6_notebook__"}
    exec(compile(source, "new-version-6.ipynb:policy", "exec"), namespace)
    cls = make_residual_policy(namespace["BreakthroughV4Policy"], weights=weights)
    policy = None

    def build(metadata, action_spec):
        nonlocal policy
        policy = cls(metadata, action_spec, **settings)
        return policy

    result = rollout(scenario, {}, steps, output, "v6_mlp" if output else None, policy_class=build)
    if weights is None:
        return np.concatenate(policy.samples_x), np.concatenate(policy.samples_y)
    diagnostics = {
        "mlp_steps": policy.mlp_steps,
        "changed_leads": policy.changed_leads,
        "mean_lead_delta_minutes": policy.lead_delta_minutes / max(policy.mlp_steps, 1),
    }
    return (*result, diagnostics)


def fit(datasets, output):
    import torch
    from train_residual_mlp import ResidualMLP, save_weights

    torch.set_num_threads(1)
    torch.manual_seed(42)
    x = np.concatenate([datasets[s][0] for s in TRAIN])
    y = np.concatenate([datasets[s][1] for s in TRAIN])
    x_val, y_val = datasets[VALIDATION]
    x_mean = x.mean(axis=0)
    x_std = np.where(x.std(axis=0) > 1e-5, x.std(axis=0), 1.0)
    y_mean = float(y.mean())
    y_std = float(max(y.std(), 1e-3))
    features, targets = torch.from_numpy((x - x_mean) / x_std), torch.from_numpy((y - y_mean) / y_std)
    val_x = torch.from_numpy(np.clip((x_val - x_mean) / x_std, -5.0, 5.0))
    model = ResidualMLP(in_dim=len(FEATURE_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    best_rmse = math.inf
    for epoch in range(1, 31):
        model.train()
        for batch in torch.randperm(len(features)).split(1024):
            optimizer.zero_grad()
            loss = torch.nn.functional.huber_loss(model(features[batch]), targets[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            y_hat = model(val_x).numpy() * y_std + y_mean
        rmse = float(np.sqrt(np.mean((y_val - y_hat) ** 2)))
        if rmse < best_rmse:
            best_rmse, best_epoch = rmse, epoch
            state = {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}

    save_weights(output / "weights.npz", output / "weights_b64.txt", x_mean, x_std, y_mean, y_std, state)
    with np.load(output / "weights.npz", allow_pickle=False) as saved:
        weights = dict(saved)
    y_hat = predict(x_val, weights)
    applied = np.clip(CORRECTION_BLEND * y_hat, -MAX_CORRECTION_K, MAX_CORRECTION_K)
    report = {
        "train": TRAIN, "validation": VALIDATION, "feature_names": FEATURE_NAMES,
        "samples": {s: len(rows[1]) for s, rows in datasets.items()},
        "architecture": [len(FEATURE_NAMES), 32, 16, 1], "selected_epoch": best_epoch,
        "validation_rmse_v6_K": float(np.sqrt(np.mean(y_val ** 2))),
        "validation_rmse_mlp_K": float(np.sqrt(np.mean((y_val - y_hat) ** 2))),
        "validation_rmse_with_inference_limits_K": float(np.sqrt(np.mean((y_val - applied) ** 2))),
    }
    write_json(output / "training.json", report)
    print(f"Training finished: {report}", flush=True)
    return weights


def morning_comfort(folder):
    with (folder / "reward_components.csv").open(newline="", encoding="utf-8") as file:
        return -0.6 * math.fsum(
            float(row["normalized_productivity_regret"]) for row in csv.DictReader(file)
            if "06" <= row["timestamp"][11:13] < "08"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    source, settings, digest = read_policy(args.notebook)
    root = Path("smart_buildings/results")
    previous = root / "v6_recovery_ab"
    previous_v6 = root / "notebook_v6_vs_v3"
    output = root / "v6_mlp_fairbanks"
    output.mkdir(parents=True, exist_ok=True)
    for path, key in ((previous, "v6_notebook_sha256"), (previous_v6, "notebook_sha256")):
        if json.loads((path / "comparison.json").read_text(encoding="utf-8"))[key] != digest:
            raise ValueError("Notebook does not match the saved reference policy")

    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {s: pool.submit(run, s, source, settings, COLLECT_STEPS) for s in (*TRAIN, VALIDATION)}
        datasets = {}
        for scenario, job in jobs.items():
            x, y = job.result()
            datasets[scenario] = x, y
            np.savez_compressed(output / (scenario.replace("/", "_") + ".npz"), X=x, y=y)
            print(f"Collected {scenario}: {len(y):,} zone-step samples", flush=True)
        weights = fit(datasets, output)
        jobs = {s: pool.submit(run, s, source, settings, HOLDOUT_STEPS, output, weights) for s in SCENARIOS}
        scenarios = {}
        for scenario, job in jobs.items():
            mlp, keys, diagnostics = job.result()
            mlp["weighted_comfort_penalty_06_08"] = morning_comfort(output / scenario / "v6_mlp")
            v6_path = previous_v6 / scenario / "notebook_v6" if scenario == SCENARIOS[0] else previous / scenario / "v6"
            paths = {"v6": v6_path, "adaptive_rate": previous / scenario / "adaptive_rate"}
            scenarios[scenario] = {"v6_mlp": mlp, "mlp_diagnostics": diagnostics}
            for label, path in paths.items():
                scenarios[scenario][label] = baseline(path, keys)
                scenarios[scenario][label]["weighted_comfort_penalty_06_08"] = morning_comfort(path)
            print(f"{scenario}: {scenarios[scenario]}", flush=True)
    mean_score = {label: math.fsum(row[label]["score"] for row in scenarios.values()) / len(scenarios)
                  for label in ("v6", "adaptive_rate", "v6_mlp")}
    write_json(output / "comparison.json", {
        "steps": HOLDOUT_STEPS, "notebook_sha256": digest, "scenarios": scenarios, "mean_score": mean_score,
    })


if __name__ == "__main__":
    main()
