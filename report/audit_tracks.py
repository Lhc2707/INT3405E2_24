"""Read-only extension to audit.py for the research tracks. Run from the repo root."""
from pathlib import Path
import csv
import base64
import hashlib
import io
import json
import math
import subprocess
import re
import zlib

import numpy as np

K = Path("starter-kit")
R = K / "results"
S = K / "smart_buildings/results"
Q = R / "v3-residual-mlp"


def archived(name):
    return subprocess.check_output(["git", "show", "fe2f8c35:starter-kit/" + name])


def report(path):
    return json.loads((path / "comparison.json").read_bytes())


def same(a, b):
    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10), (a, b)


def diagnose():
    base = json.loads(archived("loss_diagnosis_report.json"))
    reset = json.loads(archived("v2_evaluation_report.json"))
    pwm = json.loads(archived("v3_evaluation_report.json"))
    assert base == reset["v1"] and reset["v2"] == pwm["v2"]
    keys = ["prod_loss", "elec_cost_loss", "gas_cost_loss", "carbon_total_loss"]
    for block in (base, reset["v2"], pwm["v3"]):
        assert len(block) == 4
        for r in block:
            assert (r["steps"] if "steps" in r else sum(z["steps"] for z in r["windows"].values())) == 8640
            total = r["total_loss"]
            assert abs(total - sum(r["components"][k] for k in keys)) < 1e-4
            if block is base:
                print(r["scenario"], *[round(r["components"][k], 4) for k in keys],
                      total, 100*r["windows"]["1_morning_precond"]["loss"]/total)
        reward = sum(r["total_reward"] for r in block)
        print("Diagnosis", reward, -reward/34560, "overlap",
              sum(r["simultaneous_cr"]["steps"] for r in block),
              sum(r["simultaneous_cr"]["reward_loss"] for r in block))
    for r, t in zip(reset["v2"], pwm["v3"], strict=True):
        assert r["scenario"] == t["scenario"]
        print(r["scenario"], r["simultaneous_cr"]["reward_loss"], t["simultaneous_cr"]["reward_loss"])
    ckpt = archived("best_v5_weights.npz")
    actor = np.load(io.BytesIO(ckpt), allow_pickle=False)
    assert actor["ahu_head_w"].shape == (128, 4) and actor["glob_head_w"].shape == (64, 3)
    assert all(not actor[k].any() for k in ("ahu_head_w", "ahu_head_b", "glob_head_w", "glob_head_b"))
    nb = json.loads(archived("kaggle_submission_v5.ipynb"))
    src = "\n".join("".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"]=="code")
    payload = re.search(r'EMBEDDED_V5_WEIGHTS_B64: str = "([^"]+)"', src).group(1)
    embedded = np.load(io.BytesIO(zlib.decompress(base64.b64decode(payload))), allow_pickle=False)
    assert set(embedded.files) == set(actor.files)
    assert all(np.array_equal(actor[k], embedded[k]) for k in actor.files)
    print("PPO", hashlib.sha256(ckpt).hexdigest(), "head norms",
          np.linalg.norm(actor["ahu_head_w"]), np.linalg.norm(actor["glob_head_w"]))


def forecast():
    d = report(Q)
    model = np.load(Q/"model.npz", allow_pickle=False)
    errors = {}
    for f in sorted(Q.glob("test-*.npz")):
        data = dict(np.load(f, allow_pickle=False))
        x = (data["features"] - model["mean"]) / model["scale"]
        for i in [0, 1]:
            x = np.tanh(x @ model[f"weight{i}"] + model[f"bias{i}"])
        pred = data["v3"] + np.clip((x @ model["weight2"] + model["bias2"]).ravel(), -1, 1)
        for h in [3, 6, 12]:
            mask = (data["horizon"] == h) & (data["wait"] <= 3.25)
            for name, y in [("v3", data["v3"]), ("rls", data["rls"]), ("mlp", pred)]:
                errors.setdefault((h*5, name), []).extend(abs(y[mask]-data["actual"][mask]))
    for (minutes, method), values in errors.items():
        mae = float(np.mean(values))
        same(mae, d["forecast_mae_pooled"][str(minutes)][method])
        print("MAE", minutes, method, len(values), mae)


def episode(path, n):
    with (path/"reward_components.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))[:n]
    assert len(rows) == n
    timeline = [(r["timestamp"], float(r["total_occupancy"])) for r in rows]
    def total(key):
        return math.fsum(float(r[key]) for r in rows)
    return timeline, np.array([abs(total("agent_reward")/n), total("electricity_energy_cost"),
                              total("natural_gas_energy_cost"), -0.6*total("normalized_productivity_regret")])


def tracks():
    results = {}
    def add(name, sc, base, arm, scores, n=8640):
        t, b = episode(base, n)
        u, a = episode(arm, n)
        assert t == u, (name, sc, "different timeline or total occupancy")
        for y, expected in zip([b, a], scores, strict=True):
            same(y[0], expected["score"])
            for i, key in enumerate(("electricity_usd", "natural_gas_usd", "weighted_comfort_penalty"), 1):
                if key in expected:
                    same(y[i], expected[key])
        results.setdefault(name, {})[sc] = (b, a)

    for weather, row in report(Q)["control"].items():
        den = weather == "denver_6"
        sc = ("building_train_8/" if den else "building_train_1/") + weather
        ref = (R/"v3-rls-5d-baseline"/sc/"v3_forecast_baseline" if den
               else R/"v3-baseline"/sc/"optimized_heat_balance_dispatch")
        for key, path in [("rls", R/"v3-rls-5d"/sc/"v3_rls"),
                          ("mlp", Q/"evals/mlp"/sc/"v3_residual_mlp"),
                          ("physics_prestart", Q/"evals/physics"/sc/"v3_physics_prestart")]:
            add(key, sc, ref, path, (row["v3"], row[key]), 1440)
    for weather, row in report(R/"hybrid-dispatch-30d")["scenarios"].items():
        sc = "building_train_8/"+weather
        add("hybrid", sc, S/sc/"optimized_heat_balance_dispatch",
            R/"hybrid-dispatch-30d"/sc/"hybrid_dispatch_v2", (row["my_policy"], row["hybrid_new"]))
    for root, ref, alt in [("airflow_ab", "optimized_heat_balance_dispatch", "airflow_aware_dispatch"),
                           ("cma_es", "v3", "cma_es_v3")]:
        for key, row in report(S/root)["scenarios"].items():
            sc = key if "/" in key else "building_train_8/"+key
            add(root, sc, S/root/sc/ref, S/root/sc/alt, (row[ref], row[alt]))
    for root, arms in [("v6_climate_params_ab", ["mild_margin", "mild_gain"]),
                       ("v6_combined_climate_ab", ["combined", "early_risk", "cooling_lookahead"]),
                       ("v6_early_heat_ab", ["early_fixed", "early_risk"])]:
        for sc, row in report(S/root)["scenarios"].items():
            base = S/"notebook_v6_vs_v3"/sc/"notebook_v6"
            if sc.startswith("building_train_1/"):
                base = S/"v6_recovery_ab"/sc/"v6"
            if sc.startswith("building_train_4/"):
                base = S/"v6_early_heat_cross_climate"/sc/"v6"
            for arm in arms:
                ref = row[arm]["v6"] if "v6" in row[arm] else row["v6"]["metrics"]
                path = S/root/sc/arm
                if not path.exists():
                    path = K/row[arm]["saved_run"]
                add(root+"/"+arm, sc, base, path, (ref, row[arm]["metrics"]))
    root = S/"v6_parameter_screen"
    d = report(root)
    for key, row in d["holdout"].items():
        sc = d["holdout_windows"][key]["scenario"]
        p = root/"holdout"/sc
        add("bundle", sc, p/"gain_only", p/"combined",
            (row["gain_only"]["metrics"], row["combined"]["metrics"]))
    for sc, row in report(S/"v8_vs_v6_combined")["scenarios"].items():
        add("graph", sc, S/"v6_combined_climate_ab"/sc/"combined", S/"v8_vs_v6_combined"/sc/"v8",
            (row["v6_combined"], row["v8"]))
    return results


if __name__ == "__main__":
    diagnose()
    forecast()
    results = tracks()
    for name, rows in results.items():
        b, a = np.sum(list(rows.values()), axis=0)
        print(name, len(rows), b[0]/len(rows), a[0]/len(rows), 100*(a[0]/b[0]-1), (a-b)[1:])
    print(sum(map(len, results.values())), "contrasts, including reused controls")
