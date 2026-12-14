#!/usr/bin/env python3
"""Build and end-to-end smoke-test `kaggle_submission_v8.ipynb` (`build_and_test_notebook_v8.py`).

Embeds trained V8 CMA-ES latent parameters (`best_v8_params.npz` -> `V8_EMBEDDED_PARAMS_B64`)
directly into a 100% offline pure-NumPy Kaggle submission notebook (`my_policy_v4.py` +
`my_policy_v7.py` + `my_policy_v8.py` + Python 3.13 Numba-safe `SmartBuildingsInferenceServer`).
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

from my_policy_v8 import (  # noqa: E402
    V8_PARAM_DIM,
    decode_v8_latent_vector,
    encode_v8_params_b64,
    load_v8_params_npz,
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
        out_path = PROJECT_ROOT / "kaggle_submission_v8.ipynb"

    if weights_path is not None and weights_path.exists():
        z_vec = load_v8_params_npz(weights_path)
    else:
        default_npz = PROJECT_ROOT / "best_v8_params.npz"
        z_vec = load_v8_params_npz(default_npz) if default_npz.exists() else np.zeros(V8_PARAM_DIM, dtype=np.float64)

    b64_payload = encode_v8_params_b64(z_vec)
    decoded = decode_v8_latent_vector(z_vec)

    v4_src = (PROJECT_ROOT / "my_policy_v4.py").read_text(encoding="utf-8")
    v7_src = (PROJECT_ROOT / "my_policy_v7.py").read_text(encoding="utf-8")
    v8_src = (PROJECT_ROOT / "my_policy_v8.py").read_text(encoding="utf-8")

    # Inject embedded Base64 parameters cleanly into `V8_EMBEDDED_PARAMS_B64`
    v8_injected, n_rep = re.subn(
        r'V8_EMBEDDED_PARAMS_B64:\s*str\s*=\s*"[^"]*"',
        f'V8_EMBEDDED_PARAMS_B64: str = "{b64_payload}"',
        v8_src,
        count=1,
    )
    if n_rep != 1:
        raise RuntimeError("Failed to inject V8_EMBEDDED_PARAMS_B64 into my_policy_v8.py source.")

    is_zero = bool(np.all(np.abs(z_vec) <= 1e-12))
    md_header = (
        "# NeurIPS 2026 Smart Buildings — Breakthrough Physics V8 Submission (`CMA-ES Calibrated V7-GraphExact`)\n"
        f"- **Mode:** `BreakthroughV8Policy` (`dim={V8_PARAM_DIM}`, `{'Zero-Init V7-GraphExact parity' if is_zero else 'CMA-ES Val-OOD Mean Calibrated'}`)\n"
        f"- **Decoupled Margins:** `BASE_MARGIN_HEAT={decoded['BASE_MARGIN_HEAT']:.4f} K`, `BASE_MARGIN_COOL={decoded['BASE_MARGIN_COOL']:.4f} K`\n"
        f"- **Pre-Conditioning:** `JIT_LEAD_SCALE={decoded['JIT_LEAD_SCALE']:.4f}`, `PRECOND_STEPS_OFFSET={decoded['PRECOND_STEPS_OFFSET']:.3f}`\n"
        "- **100% Offline Pure NumPy:** `0` external dependencies, `guarded_steps = 0`, `~1.1 ms/step` on 85-zone buildings.\n"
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


class SubmissionPolicy(BreakthroughV8Policy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec=None):
        try:
            smart_buildings_inference_server.Policy.__init__(self, building_meta_data, action_spec)
        except TypeError:
            smart_buildings_inference_server.Policy.__init__(self)
        BreakthroughV8Policy.__init__(self, building_meta_data, action_spec)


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
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(v8_injected)},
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
    assert len(nb["cells"]) == 5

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
    for c_idx in (1, 2, 3, 4):
        exec("".join(nb["cells"][c_idx]["source"]), ns)
    assert captured.get("ran") is True
    policy_cls = captured["policy_cls"]

    # Locate a real scenario locally, in cwd, or on Kaggle
    sc_dir = None
    for cand_base in (
        PROJECT_ROOT / "smart_buildings" / "training_scenarios",
        Path.cwd() / "smart_buildings" / "training_scenarios",
    ):
        cand = cand_base / "building_train_8" / "phoenix_4"
        if cand.exists():
            sc_dir = cand.resolve()
            break
    if sc_dir is None and Path("/kaggle/input").exists():
        for root, dirs, _ in os.walk("/kaggle/input"):
            if "training_scenarios" in dirs:
                cand = Path(root) / "training_scenarios" / "building_train_8" / "phoenix_4"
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
    parser.add_argument("--weights", type=str, default="", help="Path to best_v8_params.npz")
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
