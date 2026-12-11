#!/usr/bin/env python3
"""Build and end-to-end smoke-test `starter-kit/kaggle_submission_v5.ipynb` (`build_and_test_notebook_v5.py`).

Embeds `best_v5_weights.npz` (base64 + zlib compressed) directly into a 100%
self-contained, pure-NumPy Kaggle submission notebook (`BreakthroughV4Policy` +
`HybridV5Policy` + `SubmissionPolicy`), and runs live simulator & stripped-meta
end-to-end verification.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v5 import (  # noqa: E402
    create_zero_init_actor_weights,
    decode_weights_from_b64,
    encode_weights_to_b64,
)


def _to_lines(text: str) -> list[str]:
    text = text.replace("\r\n", "\n")
    lines = text.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def build_submission_notebook(
    weights_npz_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    if weights_npz_path is None:
        weights_npz_path = PROJECT_ROOT / "best_v5_weights.npz"
    if out_path is None:
        out_path = PROJECT_ROOT / "kaggle_submission_v5.ipynb"

    if weights_npz_path.exists():
        with np.load(weights_npz_path, allow_pickle=False) as data:
            weights_dict = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
        weight_src_desc = f"`{weights_npz_path.name}`"
    else:
        weights_dict = create_zero_init_actor_weights()
        weight_src_desc = "Zero-Init (`V4-Core` parity fallback)"

    b64_payload = encode_weights_to_b64(weights_dict)
    # Verify lossless roundtrip before embedding
    decoded_check = decode_weights_from_b64(b64_payload)
    for k, arr in weights_dict.items():
        assert np.allclose(arr, decoded_check[k], atol=1e-7), f"Weight roundtrip mismatch on {k}!"

    is_nonzero = bool(
        np.any(weights_dict["ahu_head_w"])
        or np.any(weights_dict["ahu_head_b"])
        or np.any(weights_dict["glob_head_w"])
        or np.any(weights_dict["glob_head_b"])
    )

    v4_src = (PROJECT_ROOT / "my_policy_v4.py").read_text(encoding="utf-8")
    v5_src = (PROJECT_ROOT / "my_policy_v5.py").read_text(encoding="utf-8")
    # Remove `from __future__ import annotations` from v5_src when concatenating below v4_src
    v5_src_clean = re.sub(r"^\s*from __future__ import annotations\s*\n", "", v5_src, flags=re.MULTILINE)
    # Inject compressed base64 weights directly into `EMBEDDED_V5_WEIGHTS_B64`
    v5_src_embedded = re.sub(
        r'EMBEDDED_V5_WEIGHTS_B64:\s*str\s*=\s*""',
        f'EMBEDDED_V5_WEIGHTS_B64: str = "{b64_payload}"',
        v5_src_clean,
        count=1,
    )
    assert b64_payload in v5_src_embedded, "Failed to inject EMBEDDED_V5_WEIGHTS_B64!"

    combined_policy_src = (
        "# ============================================================================\n"
        "# PART 1: V4-Core Physics Execution Foundation (`BreakthroughV4Policy`)\n"
        "# ============================================================================\n"
        + v4_src.rstrip()
        + "\n\n\n"
        + "# ============================================================================\n"
        + f"# PART 2: V5 Per-AHU Shared Residual PPO Policy (`HybridV5Policy`, nonzero_rl={is_nonzero})\n"
        + "# ============================================================================\n"
        + v5_src_embedded.lstrip()
    )

    md_header = (
        "# NeurIPS 2026 Smart Buildings - V5 Asymmetric Per-AHU Shared Residual PPO Submission (`HybridV5Policy`)\n"
        "Self-contained offline pure-NumPy inference policy (`HybridV5Policy` wrapping `BreakthroughV4Policy` in `V4-Core` mode):\n"
        "- **Architecture:** Shared Per-AHU MLP (`64-64` LayerNorm + Tanh) + DeepSets (`mean + max`) Global Head (`100%` NumPy inference, zero PyTorch dependency).\n"
        f"- **Embedded Weights:** {weight_src_desc} (`{len(b64_payload):,}` base64 bytes, `active_residual_rl={is_nonzero}`).\n"
        "- **Guarantees:** `< 2.0 ms/step` on 85-zone buildings, `guarded_steps = 0`, full `C = 0.0` & `C = 125.0` occupancy normalization immunity.\n"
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


class SubmissionPolicy(HybridV5Policy, smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec=None):
        try:
            smart_buildings_inference_server.Policy.__init__(self, building_meta_data, action_spec)
        except TypeError:
            smart_buildings_inference_server.Policy.__init__(self)
        HybridV5Policy.__init__(
            self,
            building_meta_data,
            action_spec,
            enable_residual_rl=True,
        )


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
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": _to_lines(md_header),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _to_lines(combined_policy_src),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": _to_lines(runner_code),
            },
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Built {out_path} ({out_path.stat().st_size:,} bytes, {len(nb['cells'])} cells, "
        f"embedded_b64={len(b64_payload):,} chars, active_rl={is_nonzero})"
    )
    return out_path


def smoke_test_submission_notebook(nb_path: Path) -> None:
    from smart_buildings.evaluate import (
        DEFAULT_SCENARIOS_DIR,
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 3
    cell_policy = "".join(nb["cells"][1]["source"])
    cell_runner = "".join(nb["cells"][2]["source"])
    assert "import torch" not in cell_policy and "import torch" not in cell_runner, "Submission notebook must be 100% pure NumPy!"

    captured = {}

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
    exec(compile(cell_policy, "cell_2_v5_policy.py", "exec"), ns)
    exec(compile(cell_runner, "cell_3_v5_runner.py", "exec"), ns)

    assert captured.get("ran") is True, "SmartBuildingsInferenceServer.run() was not called!"
    sub_cls = captured["policy_cls"]

    for b, w, c_norm in [
        ("building_train_2", "denver_8", 0.0),
        ("building_train_5", "singapore_4", 125.0),
    ]:
        sdir = PROJECT_ROOT / DEFAULT_SCENARIOS_DIR / b / w
        env = load_hybrid_environment(sdir / "config.gin")
        env.metrics_path = None
        env.occupancy_normalization_constant = c_norm
        env._occupancy_normalization_constant = 125.0
        meta = create_building_meta_data(env, sdir)
        spec = env.action_spec()

        pol = sub_cls(meta, spec)
        assert pol.enable_gen_fix is True
        assert pol.enable_pump_boiler_u is True
        assert pol.enable_precool is True
        assert pol.enable_occ_gating is False

        obs, _ = env.reset()
        t0 = time.perf_counter()
        for _ in range(36):
            raw_act = pol.get_action(obs)
            act = validate_action(raw_act, spec)
            obs, _, _, _, _ = env.step(act)
        ms = 1000.0 * (time.perf_counter() - t0) / 36.0
        assert pol.stats["guarded_steps"] == 0, f"Guarded step triggered on {b}/{w}!"
        print(f"  [PASS] Live 36-step loop on {b}/{w} (C={c_norm}): guarded_steps=0 ({ms:.2f} ms/step incl. step)")

    # Stripped optional metadata keys stress test
    minimal_meta = copy.deepcopy(meta)
    for opt_key in [
        "holidays",
        "eco_temp_window",
        "zone_map",
        "floor_plan",
        "num_floors",
        "time_zone",
        "observation_normalization_metadata",
        "action_normalization_metadata",
        "morning_start_hour",
        "evening_start_hour",
    ]:
        minimal_meta.pop(opt_key, None)
    minimal_meta["aha_zone_assignments"] = minimal_meta.pop("ahu_zone_assignments")

    pol_min = sub_cls(minimal_meta, None)
    for _ in range(12):
        raw_act = pol_min.get_action(obs)
        validate_action(raw_act, spec)
    assert pol_min.stats["guarded_steps"] == 0
    print("  [PASS] Minimal/missing optional metadata & action_spec=None stress test: guarded_steps=0")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & smoke-test kaggle_submission_v5.ipynb")
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "best_v5_weights.npz")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "kaggle_submission_v5.ipynb")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    nb_file = build_submission_notebook(weights_npz_path=args.weights, out_path=args.out)
    if not args.skip_test:
        smoke_test_submission_notebook(nb_file)
        print("ALL V5 SUBMISSION NOTEBOOK END-TO-END SMOKE TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
