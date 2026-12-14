#!/usr/bin/env python3
"""Build and end-to-end smoke-test `kaggle_submission_v9.ipynb` (`build_and_test_notebook_v9.py`).

Packs `my_policy_v4.py` + `my_policy_v7.py` + `my_policy_v8.py` + `my_policy_v8_5.py`
+ `my_policy_v9.py` with embedded V9 contextual CMA-ES weights (`theta in R^24` +
`z_anchor in R^20` -> `V9_EMBEDDED_WEIGHTS_B64`) into a 100% offline pure-NumPy
Kaggle submission notebook.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import types
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v8 import decode_v8_params_b64, load_v8_params_npz  # noqa: E402
from my_policy_v9 import (  # noqa: E402
    V9_DEFAULT_ANCHOR_B64,
    V9_PARAM_DIM,
    V9_PARAM_NAMES,
    encode_v9_weights_b64,
    load_v9_weights_npz,
)


def _to_lines(text: str) -> list[str]:
    text = text.replace("\r\n", "\n")
    lines = text.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def build_notebook(
    weights_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    if out_path is None:
        out_path = PROJECT_ROOT / "kaggle_submission_v9.ipynb"

    default_v9_npz = PROJECT_ROOT / "best_v9_weights.npz"
    local_v8_npz = PROJECT_ROOT / "best_v8_params.npz"

    weight_source_label = "Zero-Init (100% V8.5-Local 0.00931 exact parity)"
    if weights_path is not None and weights_path.exists():
        theta_vec, z_anchor = load_v9_weights_npz(weights_path)
        weight_source_label = f"{weights_path.name} (|theta|_2={float(np.linalg.norm(theta_vec)):.4f})"
    elif default_v9_npz.exists():
        theta_vec, z_anchor = load_v9_weights_npz(default_v9_npz)
        weight_source_label = f"{default_v9_npz.name} (|theta|_2={float(np.linalg.norm(theta_vec)):.4f})"
    else:
        theta_vec = np.zeros(V9_PARAM_DIM, dtype=np.float64)
        if local_v8_npz.exists():
            z_anchor = load_v8_params_npz(local_v8_npz)
        else:
            z_anchor = decode_v8_params_b64(V9_DEFAULT_ANCHOR_B64)

    b64_payload = encode_v9_weights_b64(theta_vec, z_anchor)
    top_knobs = sorted(
        ((V9_PARAM_NAMES[i], float(theta_vec[i])) for i in range(V9_PARAM_DIM)),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    )[:5]
    top_summary = ", ".join(f"`{k}={v:+.3f}`" for k, v in top_knobs)

    v4_src = (PROJECT_ROOT / "my_policy_v4.py").read_text(encoding="utf-8")
    v7_src = (PROJECT_ROOT / "my_policy_v7.py").read_text(encoding="utf-8")
    v8_src = (PROJECT_ROOT / "my_policy_v8.py").read_text(encoding="utf-8")
    v85_src = (PROJECT_ROOT / "my_policy_v8_5.py").read_text(encoding="utf-8")
    v9_src = (PROJECT_ROOT / "my_policy_v9.py").read_text(encoding="utf-8")

    v9_injected, n_rep = re.subn(
        r'V9_EMBEDDED_WEIGHTS_B64:\s*str\s*=\s*"[^"]*"',
        f'V9_EMBEDDED_WEIGHTS_B64: str = "{b64_payload}"',
        v9_src,
        count=1,
    )
    if n_rep != 1:
        raise RuntimeError("Failed to inject V9_EMBEDDED_WEIGHTS_B64 into my_policy_v9.py source.")

    md_header = (
        "# NeurIPS 2026 Smart Buildings — Context-Adaptive Physics `V9` Submission\n"
        "- **Foundation:** `V8.5-Local` (`V8-Local` `0.00931` Kaggle LB CMA-ES 20D anchor + Cooperative Two-Pass Multi-AHU Shared Pump + Large-Building Selective Per-AHU JIT `na >= 8`).\n"
        "- **V9 24D Contextual Adapter (5-Climate Full-Covariance Mirrored CMA-ES):**\n"
        "  - Macro-hourly (`12-step`) smooth `tanh` contextual modulation across 6 dimensionless building/climate/TOU signals (`C_COLD`, `C_HOT_DIURNAL`, `C_TROPICAL`, `C_LEAKY`, `C_SCALE`, `C_TOU_PEAK`) + global V8.5 residual re-centering.\n"
        f"  - **Embedded Weights:** `{weight_source_label}`\n"
        f"  - **Top Contextual Weights:** {top_summary}\n"
    )

    runner_code = """import importlib
import inspect
import os
import sys

# Fix Kaggle Python 3.13 Numba cache & submodule binding in read-only /kaggle/input
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
try:
    import numba
    _nc = importlib.import_module("numba.core")
    _nce = importlib.import_module("numba.core.entrypoints")
    if not hasattr(numba, "core"):
        setattr(numba, "core", _nc)
    if not hasattr(_nc, "entrypoints"):
        setattr(_nc, "entrypoints", _nce)
    _nce._already_initialized = True
except Exception as _e:
    print("Numba pre-init warning:", _e)

DATA_ROOT = None
for root, dirs, _ in os.walk("/kaggle/input"):
    if "kaggle_evaluation" in dirs:
        DATA_ROOT = root
        if root not in sys.path:
            sys.path.insert(0, root)
        break

from kaggle_evaluation import smart_buildings_inference_server


class SubmissionPolicy(BreakthroughV9Policy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec=None):
        try:
            smart_buildings_inference_server.Policy.__init__(self, building_meta_data, action_spec)
        except TypeError:
            smart_buildings_inference_server.Policy.__init__(self)
        BreakthroughV9Policy.__init__(self, building_meta_data, action_spec)


inference_server = smart_buildings_inference_server.SmartBuildingsInferenceServer(
    SubmissionPolicy
)

if hasattr(inference_server, "run"):
    sig = inspect.signature(inference_server.run)
    param = sig.parameters.get("competition_data_folder")
    if param is not None and param.default is inspect.Parameter.empty and DATA_ROOT:
        inference_server.run(competition_data_folder=str(DATA_ROOT))
    else:
        try:
            inference_server.run()
        except (TypeError, FileNotFoundError):
            if DATA_ROOT and not os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
                inference_server.run(competition_data_folder=str(DATA_ROOT))
            else:
                raise
else:
    inference_server.serve()"""

    nb = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": _to_lines(md_header)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(v4_src)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(v7_src)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(v8_src)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(v85_src)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(v9_injected)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(runner_code)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {out_path} ({out_path.stat().st_size:,} bytes, {len(nb['cells'])} cells)")
    return out_path


def smoke_test_notebook(nb_path: Path) -> None:
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 7

    captured: dict = {}

    class MockBasePolicy:
        def __init__(self, *args, **kwargs):
            pass

    class MockInferenceServer:
        def __init__(self, policy_cls):
            captured["policy_cls"] = policy_cls

        def run(self, competition_data_folder=None):
            captured["ran"] = True

    pkg = types.ModuleType("kaggle_evaluation")
    sub = types.ModuleType("kaggle_evaluation.smart_buildings_inference_server")
    sub.Policy = MockBasePolicy
    sub.SmartBuildingsInferenceServer = MockInferenceServer
    pkg.smart_buildings_inference_server = sub
    sys.modules["kaggle_evaluation"] = pkg
    sys.modules["kaggle_evaluation.smart_buildings_inference_server"] = sub

    ns: dict = {"__name__": "__main__"}
    for c_idx in (1, 2, 3, 4, 5, 6):
        exec("".join(nb["cells"][c_idx]["source"]), ns)
    assert captured.get("ran") is True
    policy_cls = captured["policy_cls"]

    sc_dir = None
    for cand_base in (
        PROJECT_ROOT / "smart_buildings" / "training_scenarios",
        Path.cwd() / "smart_buildings" / "training_scenarios",
    ):
        cand = cand_base / "building_train_8" / "phoenix_4"
        if cand.exists():
            sc_dir = cand.resolve()
            break
    if sc_dir is None:
        raise FileNotFoundError("Could not locate building_train_8/phoenix_4 for smoke test.")

    sb_parent = sc_dir.parents[3]
    cwd_before = Path.cwd()
    try:
        os.chdir(sb_parent)
        env = load_hybrid_environment(sc_dir / "config.gin")
    finally:
        os.chdir(cwd_before)

    env.metrics_path = None
    env._occupancy_normalization_constant = 0.0
    meta = create_building_meta_data(env, sc_dir)
    spec = env.action_spec()

    pol = policy_cls(meta, spec)
    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res
    for _ in range(72):
        act = pol.get_action(obs)
        validate_action(act, spec)
        obs = env.step(act)[0]
    assert pol.stats["guarded_steps"] == 0

    smeta = copy.deepcopy(meta)
    for k in ("zone_map", "holidays", "eco_temp_window"):
        smeta.pop(k, None)
    pol2 = policy_cls(smeta, spec)
    res = env.reset()
    obs = res[0] if isinstance(res, tuple) else res
    for _ in range(36):
        act = pol2.get_action(obs)
        validate_action(act, spec)
        obs = env.step(act)[0]
    assert pol2.stats["guarded_steps"] == 0
    print(f"SMOKE TEST PASSED on {nb_path.name} (guarded=0, validate_action 100% OK, stripped-meta OK)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="", help="Path to V9 .npz weights")
    parser.add_argument("--out", type=str, default="", help="Output submission notebook path")
    parser.add_argument("--skip-smoke-test", action="store_true")
    args = parser.parse_args()

    w_path = Path(args.weights) if args.weights else None
    o_path = Path(args.out) if args.out else None
    nb_path = build_notebook(weights_path=w_path, out_path=o_path)
    if not args.skip_smoke_test:
        smoke_test_notebook(nb_path)


if __name__ == "__main__":
    main()
