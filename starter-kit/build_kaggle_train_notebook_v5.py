#!/usr/bin/env python3
"""Build self-contained 9-11h Kaggle background PPO training notebook (`kaggle_train_v5_ppo.ipynb`).

Packs `my_policy_v4.py`, `my_policy_v5.py`, `v5_data_pool.py`, `v5_rl_env.py`,
`train_v5_ppo.py`, `build_and_test_notebook_v5.py`, `baseline_returns.json`, and
the SHA256-verified `V4-Core` 2880-step validation cache into a clean, ready-to-commit
Kaggle Notebook (`starter-kit/kaggle_train_v5_ppo.ipynb`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent


def _to_lines(text: str) -> list[str]:
    text = text.replace("\r\n", "\n")
    lines = text.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1].rstrip("\n")
    return lines


def _pack_file_b64(path: Path) -> str:
    raw = path.read_bytes()
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _extract_v4_2880_cache_json() -> tuple[str, str] | None:
    rep_path = PROJECT_ROOT / "v4_ablation_2880_report.json"
    v4_path = PROJECT_ROOT / "my_policy_v4.py"
    if not rep_path.exists() or not v4_path.exists():
        return None
    v4_hash = hashlib.sha256(v4_path.read_bytes()).hexdigest()[:16]
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    v4_map = rep.get("results", {}).get("v4_core", {})
    if int(rep.get("steps", -1)) != 2880 or len(v4_map) < 8:
        return None
    per_sc = {k: float(v["kaggle_per_step"]) for k, v in v4_map.items()}
    payload = {
        "policy": "v4_core",
        "v4_hash": v4_hash,
        "steps": 2880,
        "elapsed_s": 0.0,
        "mean_kaggle_per_step": float(np.mean(list(per_sc.values()))),
        "guarded_steps": 0,
        "per_scenario": per_sc,
    }
    fname = f"v4_core_val8_2880_{v4_hash}.json"
    comp = base64.b64encode(zlib.compress(json.dumps(payload, indent=2).encode("utf-8"), level=9)).decode("ascii")
    return fname, comp


def build_kaggle_train_notebook(out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = PROJECT_ROOT / "kaggle_train_v5_ppo.ipynb"

    files_to_bundle = [
        "my_policy_v4.py",
        "my_policy_v5.py",
        "v5_data_pool.py",
        "v5_rl_env.py",
        "train_v5_ppo.py",
        "build_and_test_notebook_v5.py",
        "baseline_returns.json",
    ]
    bundle_dict = {fname: _pack_file_b64(PROJECT_ROOT / fname) for fname in files_to_bundle}
    v4_cache = _extract_v4_2880_cache_json()

    md_intro = """# NeurIPS 2026 Smart Buildings — `V5` Asymmetric Per-AHU Shared Residual PPO (Kaggle 4-Core Background Trainer)

Notebook chạy nền **9–11 tiếng** trên Kaggle (`Save & Run All (Commit)`, **CPU 4-core**, `0% GPU` cần thiết):
1. **Tự động dùng tối đa 4 core CPU của Kaggle** (`NUM_ENVS = 4`, mỗi tiến trình chạy độc lập 1 tòa nhà, khóa đơn luồng BLAS/Torch/Numba chống nghẽn CPU).
2. **Kho dữ liệu mở rộng triệt để (50–58 kịch bản):**
   - `POOL_MODE = "ood"` (Mặc định Pha 1): 22 kịch bản gốc ngoài tập Val + 28 tòa nhà tổng hợp (`30..135` phòng, `2..4` tầng, `U ∈ [1.05, 2.08]`, phủ cả 6 trạm khí hậu gồm `minneapolis`), đối chiếu định kỳ với mốc `V4-Core` trên 8 kịch bản OOD chuẩn.
   - `POOL_MODE = "full_all"` (Pha 2 fine-tune trước khi nộp): Toàn bộ 30/30 kịch bản gốc + 28 tòa nhà tổng hợp (`58` kịch bản).
3. **Liên thông Local <-> Kaggle (`RESUME_MODE = "auto"`):**
   - Nếu bạn upload `latest_checkpoint.pt` (từ máy Windows local `--gaming-mode` / `--overnight-mode` hoặc phiên Kaggle trước) thành một Kaggle Dataset đính kèm vào Input, notebook sẽ **tự động phát hiện và train nối tiếp**!
4. **Đầu ra lưu thẳng vào `/kaggle/working/` (tự dừng an toàn ở `MAX_HOURS = 10.6h` trước trần 12h của Kaggle):**
   - `/kaggle/working/best_v5_weights.npz`
   - `/kaggle/working/checkpoints_v5/latest_checkpoint.pt` & `best_checkpoint.pt`
   - `/kaggle/working/checkpoints_v5/train_history.jsonl`
   - `/kaggle/working/kaggle_submission_v5.ipynb` *(đã nhúng sẵn trọng số tốt nhất + kiểm tra smoke-test, sẵn sàng nộp thẳng lên Leaderboard!)*
"""

    cell_config = """# ==============================================================================
# CẤU HÌNH PHIÊN TRAIN TRÊN KAGGLE (Chỉnh tại đây trước khi bấm Save & Run All)
# ==============================================================================
POOL_MODE = "ood"          # "ood" (Pha 1: 50 kịch bản OOD) hoặc "full_all" (Pha 2 fine-tune: 58 kịch bản)
PROCEDURAL_COUNT = 28      # Số tòa nhà tổng hợp (Domain Randomization 30..135 phòng, 6 vùng khí hậu)
NUM_ENVS = 4               # Kaggle CPU cung cấp 4 vCPU -> 4 tiến trình song song tối ưu nhất
ROLLOUT_STEPS = 768        # 4 x 768 = 3,072 bước/vòng PPO
TOTAL_UPDATES = 260        # Số vòng cập nhật PPO mục tiêu (tự dừng an toàn theo MAX_HOURS)
PREWARM_UPDATES = 4        # Khóa Actor 4 vòng đầu để Critic hội tụ hàm giá trị V4-Core (bỏ qua nếu resume)
EVAL_EVERY = 10            # Đánh giá bộ 8 kịch bản OOD sau mỗi 10 vòng PPO
EVAL_STEPS = 2880          # 2880 bước (10 ngày) trên mỗi kịch bản OOD
MAX_HOURS = 10.6           # Tự động chốt sổ & lưu file ở 10.6h (tránh bị Kaggle cắt ngang ở mốc 12h)
ACTOR_LR = 1.0e-4          # Tối ưu tinh chỉnh quanh nền V4-Core (hạ xuống 5e-5 khi sang pha POOL_MODE = "full_all")
CRITIC_LR = 8.0e-4
SEED = 2026
RESUME_MODE = "auto"       # "auto": tự tìm latest_checkpoint.pt trong /kaggle/working hoặc /kaggle/input
"""

    bundle_json_str = json.dumps(bundle_dict, indent=2)
    cache_tuple_str = repr(v4_cache)

    cell_unpack = f"""import base64
import importlib
import os
import shutil
import sys
import zlib
from pathlib import Path

# Fix Numba cache path for read-only /kaggle/input environments
os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

WORK_OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else (Path.cwd() / "kaggle_working_sim")
WORK_OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR = WORK_OUT / "checkpoints_v5"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SRC_DIR = Path("/tmp/v5_train_workspace")
SRC_DIR.mkdir(parents=True, exist_ok=True)

BUNDLED_FILES = {bundle_json_str}

for fname, b64_data in BUNDLED_FILES.items():
    raw_bytes = zlib.decompress(base64.b64decode(b64_data.encode("ascii")))
    (SRC_DIR / fname).write_bytes(raw_bytes)

V4_CACHE = {cache_tuple_str}
if V4_CACHE is not None:
    cache_fname, cache_b64 = V4_CACHE
    (CKPT_DIR / cache_fname).write_bytes(zlib.decompress(base64.b64decode(cache_b64.encode("ascii"))))

# Locate `smart_buildings` in /kaggle/input (or local starter-kit fallback) and symlink into SRC_DIR
sb_found = None
for search_base in [Path("/kaggle/input"), Path.cwd(), Path.cwd().parent]:
    if not search_base.exists():
        continue
    if (search_base / "smart_buildings" / "training_scenarios").exists():
        sb_found = (search_base / "smart_buildings").resolve()
        break
    for root, dirs, _ in os.walk(search_base):
        if "smart_buildings" in dirs and (Path(root) / "smart_buildings" / "training_scenarios").exists():
            sb_found = (Path(root) / "smart_buildings").resolve()
            break
        if "training_scenarios" in dirs and "weather" in dirs and (Path(root) / "evaluate.py").exists():
            sb_found = Path(root).resolve()
            break
    if sb_found is not None:
        break

if sb_found is None:
    raise FileNotFoundError("Không tìm thấy thư mục `smart_buildings`! Hãy gắn Dataset cuộc thi vào Input của Kaggle Notebook.")

dst_sb = SRC_DIR / "smart_buildings"
if dst_sb.exists() or dst_sb.is_symlink():
    if dst_sb.is_symlink() or dst_sb.is_file():
        dst_sb.unlink()
    else:
        shutil.rmtree(dst_sb)
os.symlink(sb_found, dst_sb, target_is_directory=True)

print(f"[OK] Unpacked {{len(BUNDLED_FILES)}} V5 source files into {{SRC_DIR}}")
print(f"[OK] Linked smart_buildings -> {{sb_found}}")
"""

    cell_train = """import subprocess

# Tự động dò tìm checkpoint từ /kaggle/working hoặc Dataset đính kèm trong /kaggle/input
resume_ckpt_path = None
if RESUME_MODE:
    if RESUME_MODE != "auto" and Path(RESUME_MODE).exists():
        resume_ckpt_path = Path(RESUME_MODE).resolve()
    else:
        if (CKPT_DIR / "latest_checkpoint.pt").exists():
            resume_ckpt_path = (CKPT_DIR / "latest_checkpoint.pt").resolve()
        elif Path("/kaggle/input").exists():
            candidates = []
            for root, _, files in os.walk("/kaggle/input"):
                for fn in ("latest_checkpoint.pt", "best_checkpoint.pt"):
                    if fn in files:
                        candidates.append(Path(root) / fn)
                if "best_v5_weights.npz" in files and not (WORK_OUT / "best_v5_weights.npz").exists():
                    shutil.copy2(Path(root) / "best_v5_weights.npz", WORK_OUT / "best_v5_weights.npz")
            if candidates:
                candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                resume_ckpt_path = candidates[0].resolve()

if resume_ckpt_path is not None:
    print(f"[RESUME] Phát hiện checkpoint để train tiếp: {resume_ckpt_path}")
else:
    print("[FRESH START] Khởi chạy từ Zero-Init V4-Core + Critic Pre-warming.")

cmd = [
    sys.executable,
    "-u",
    str(SRC_DIR / "train_v5_ppo.py"),
    "--pool", str(POOL_MODE),
    "--procedural-count", str(PROCEDURAL_COUNT),
    "--num-envs", str(NUM_ENVS),
    "--rollout-steps", str(ROLLOUT_STEPS),
    "--total-updates", str(TOTAL_UPDATES),
    "--prewarm-updates", str(PREWARM_UPDATES),
    "--eval-every", str(EVAL_EVERY),
    "--eval-steps", str(EVAL_STEPS),
    "--max-hours", str(MAX_HOURS),
    "--actor-lr", str(ACTOR_LR),
    "--critic-lr", str(CRITIC_LR),
    "--seed", str(SEED),
    "--device", "cpu",
    "--checkpoint-dir", str(CKPT_DIR),
    "--best-weights-out", str(WORK_OUT / "best_v5_weights.npz"),
]
if resume_ckpt_path is not None:
    cmd.extend(["--resume", str(resume_ckpt_path)])

print("Running command:", " ".join(cmd))
proc = subprocess.Popen(
    cmd,
    cwd=str(SRC_DIR),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
ret_code = proc.wait()
if ret_code != 0:
    raise RuntimeError(f"train_v5_ppo.py exited with non-zero code {ret_code}")
"""

    cell_export = """# Đóng gói tự động trọng số tốt nhất thành `kaggle_submission_v5.ipynb` ngay trong `/kaggle/working/`
build_cmd = [
    sys.executable,
    "-u",
    str(SRC_DIR / "build_and_test_notebook_v5.py"),
    "--weights", str(WORK_OUT / "best_v5_weights.npz"),
    "--out", str(WORK_OUT / "kaggle_submission_v5.ipynb"),
]
subprocess.run(build_cmd, cwd=str(SRC_DIR), check=True)

print("\\n=== DANH SÁCH FILE KẾT QUẢ TRONG /kaggle/working/ ===")
for p in sorted(WORK_OUT.rglob("*")):
    if p.is_file():
        print(f"  {p.relative_to(WORK_OUT)}  ({p.stat().st_size:,} bytes)")
"""

    nb = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": _to_lines(md_intro)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(cell_config)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(cell_unpack)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(cell_train)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _to_lines(cell_export)},
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built {out_path} ({out_path.stat().st_size:,} bytes, {len(nb['cells'])} cells)")
    return out_path


if __name__ == "__main__":
    build_kaggle_train_notebook()
