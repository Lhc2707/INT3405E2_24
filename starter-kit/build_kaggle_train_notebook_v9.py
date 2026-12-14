#!/usr/bin/env python3
"""Build self-contained Kaggle 4-Core CPU CMA-ES training notebook (`kaggle_train_v9_cmaes.ipynb`).

Packs `my_policy_v4.py`, `my_policy_v7.py`, `my_policy_v8.py`, `my_policy_v8_5.py`,
`my_policy_v9.py`, `train_v9_cmaes.py`, `build_and_test_notebook_v9.py`,
`best_v8_params.npz`, and any pre-computed `val_ref_v85_*.json` cache into
`starter-kit/kaggle_train_v9_cmaes.ipynb`.
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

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


def build_kaggle_train_notebook(out_path: Path | None = None) -> Path:
    if out_path is None:
        out_path = PROJECT_ROOT / "kaggle_train_v9_cmaes.ipynb"

    files_to_bundle = [
        "my_policy_v4.py",
        "my_policy_v7.py",
        "my_policy_v8.py",
        "my_policy_v8_5.py",
        "my_policy_v9.py",
        "train_v9_cmaes.py",
        "build_and_test_notebook_v9.py",
    ]
    if (PROJECT_ROOT / "best_v8_params.npz").exists():
        files_to_bundle.append("best_v8_params.npz")

    bundle_dict = {fname: _pack_file_b64(PROJECT_ROOT / fname) for fname in files_to_bundle}

    val_caches: dict[str, str] = {}
    ckpt_dir = PROJECT_ROOT / "checkpoints_v9"
    if ckpt_dir.exists():
        for cf in sorted(ckpt_dir.glob("val_ref_v85_*.json")):
            val_caches[cf.name] = _pack_file_b64(cf)

    md_intro = """# NeurIPS 2026 Smart Buildings — `V9` Contextual Full-Covariance Mirrored CMA-ES Trainer (`18D` Drift-Proof on `V8.5-Local 0.00931`)

Notebook chạy nền **9–11 tiếng** trên Kaggle (`Save & Run All (Commit)`, **CPU 4-core**, `0% GPU` cần thiết):
1. **Kiến trúc V9 (`BreakthroughV9Policy` bọc trên `V8.5-Local`, mỏ neo `0.00931` Kaggle LB):**
   - Tách 6 tín hiệu ngữ cảnh chuẩn hóa cấp tòa nhà & biểu giá TOU (`C_COLD`, `C_HOT_DIURNAL`, `C_TROPICAL`, `C_LEAKY`, `C_SCALE`, `C_TOU_PEAK`) cập nhật mỗi giờ (`12 bước`) qua ánh xạ mượt `tanh` 18 chiều (khóa chống trôi `UA_NIGHT_RATE` & `OCC_MAX_SPREAD` theo `V8-Local`).
   - Bảo toàn **Zero-Regression tuyệt đối**: tại `theta = 0`, V9 khớp `0.0000%` từng con số với `V8.5-Local` (`guarded_steps = 0`).
2. **CMA-ES Ma trận hiệp phương sai đầy đủ trên 5 vùng khí hậu (`d = 18`, `lambda = 12` = 6 cặp đối xứng, `mu = 6`) + Ghim cố định Worker:**
   - Huấn luyện đồng thời trên **đủ 5 trạm khí hậu** (`fairbanks_7`, `denver_7`, `phoenix_6` [85z], `singapore_7` [nhiệt đới 24/7], `atlanta_1` [30z]) hoàn toàn tách rời 8 kịch bản Val OOD, với lát cắt đa giai đoạn `1152` bước (4 ngày trọn vẹn).
   - Cứ mỗi `VAL_EVERY = 5` thế hệ, chấm trực tiếp **vector trung bình `m`** trên 8 kịch bản `VAL_8_SCENARIOS` bằng **hàm mục tiêu vật lý thuần (`box_alpha = 0.0`)** để không bỏ sót bất kỳ kỷ lục OOD thật nào.
3. **Liên thông Local <-> Kaggle (`RESUME_MODE = "auto"`) & Xuất thẳng Notebook nộp bài:**
   - Tự động dò `latest_v9_checkpoint.json` từ `/kaggle/working/checkpoints_v9` hoặc Dataset đính kèm trong `/kaggle/input` để train nối tiếp.
   - Khi kết thúc (hoặc chạm ngưỡng an toàn `MAX_HOURS = 10.6h`), tự động nhúng trọng số tốt nhất và chạy smoke-test ra `/kaggle/working/kaggle_submission_v9.ipynb` sẵn sàng nộp Leaderboard!
"""

    cell_config = """# ==============================================================================
# CẤU HÌNH PHIÊN TRAIN V9 CONTEXTUAL CMA-ES TRÊN KAGGLE (Chỉnh trước khi Run All)
# ==============================================================================
GENERATIONS = 35           # Tổng số thế hệ CMA-ES mục tiêu (tự dừng an toàn ở MAX_HOURS)
POP_SIZE = 12              # lambda = 12 (6 cặp đối xứng chuẩn cho d = 18)
SIGMA0 = 0.30              # Độ rộng bước nhảy khởi tạo trên không gian contextual residual
TRAIN_STEPS_MIN = 1152     # 4 ngày trọn vẹn (1152 bước) — xoay vòng Đầu/Giữa/Cuối tháng
TRAIN_STEPS_MAX = 1152     # 4 ngày trọn vẹn (khóa cứng bộ lọc online theo V8-Local 0.00931)
VAL_EVERY = 5              # Chấm vector trung bình `m` trên 8 kịch bản Val OOD mỗi 5 thế hệ
VAL_STEPS = 2880           # 10 ngày (2880 bước) trên mỗi kịch bản Val OOD
NUM_WORKERS = 4            # Kaggle CPU có 4 vCPU -> 4 worker ghim cố định tòa nhà
MAX_HOURS = 10.6           # Tự dừng & đóng gói an toàn ở 10.6h (trước trần 12h Kaggle)
SEED = 2026
VERIFY_ZERO_FIRST = True   # Kiểm tra Zero-Regression theta=0 khớp 0.0000% V8.5-Local trước khi train
ZERO_CHECK_STEPS = 576     # 2 ngày (bao phủ cả Chủ Nhật + Thứ Hai có tải thực) lúc khởi động
RESUME_MODE = "auto"       # "auto": tự tìm latest_v9_checkpoint.json trong working/input
"""

    bundle_json_str = json.dumps(bundle_dict, indent=2)
    caches_json_str = json.dumps(val_caches, indent=2)

    cell_unpack = f"""import base64
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

if Path("/kaggle").exists():
    os.environ["NUMBA_CACHE_DIR"] = "/tmp/numba_cache"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"

IS_KAGGLE = Path("/kaggle/working").exists()
WORK_OUT = Path("/kaggle/working") if IS_KAGGLE else (Path.cwd() / "starter-kit" / "kaggle_v9_working_sim" if (Path.cwd() / "starter-kit").exists() else Path.cwd() / "kaggle_v9_working_sim")
WORK_OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR = WORK_OUT / "checkpoints_v9"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

SRC_DIR = Path("/tmp/v9_cmaes_workspace") if IS_KAGGLE else (WORK_OUT / "_v9_src")
SRC_DIR.mkdir(parents=True, exist_ok=True)

BUNDLED_FILES = {bundle_json_str}
for fname, b64_data in BUNDLED_FILES.items():
    raw_bytes = zlib.decompress(base64.b64decode(b64_data.encode("ascii")))
    (SRC_DIR / fname).write_bytes(raw_bytes)

VAL_CACHES = {caches_json_str}
for c_name, c_b64 in VAL_CACHES.items():
    target_cf = CKPT_DIR / c_name
    if not target_cf.exists():
        target_cf.write_bytes(zlib.decompress(base64.b64decode(c_b64.encode("ascii"))))

# Locate `smart_buildings` in /kaggle/input or local workspace
sb_found = None
for search_base in [Path("/kaggle/input"), Path.cwd() / "starter-kit", Path.cwd(), Path.cwd().parent]:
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
    raise FileNotFoundError("Không tìm thấy thư mục `smart_buildings`! Hãy đính kèm Competition Dataset vào Input.")

dst_sb = SRC_DIR / "smart_buildings"
RUN_CWD = SRC_DIR
if not dst_sb.exists():
    try:
        os.symlink(sb_found, dst_sb, target_is_directory=True)
    except OSError:
        RUN_CWD = sb_found.parent.resolve()

SCENARIOS_ROOT = sb_found / "training_scenarios"
print(f"[OK] Unpacked {{len(BUNDLED_FILES)}} V9 source files into {{SRC_DIR}}")
print(f"[OK] Linked smart_buildings -> {{sb_found}} (RUN_CWD={{RUN_CWD}})")
"""

    cell_train = """# 1. Kiểm tra Zero-Regression ở theta = 0 (khớp 0.0000% V8.5-Core)
env_sub = os.environ.copy()
py_paths = [str(SRC_DIR), str(sb_found.parent)]
if env_sub.get("PYTHONPATH"):
    py_paths.append(env_sub["PYTHONPATH"])
env_sub["PYTHONPATH"] = os.pathsep.join(py_paths)

if VERIFY_ZERO_FIRST:
    zero_cmd = [
        sys.executable,
        "-u",
        str(SRC_DIR / "train_v9_cmaes.py"),
        "--verify-zero-regression",
        "--zero-check-steps", str(ZERO_CHECK_STEPS),
        "--val-scenarios", "building_train_1/atlanta_2,building_train_2/denver_8",
        "--num-workers", str(min(2, int(NUM_WORKERS))),
        "--scenarios-dir", str(SCENARIOS_ROOT),
        "--checkpoint-dir", str(CKPT_DIR),
    ]
    print("Running V9 Zero-Regression check:", " ".join(zero_cmd))
    subprocess.run(zero_cmd, cwd=str(RUN_CWD), env=env_sub, check=True)

# 2. Tự động dò tìm checkpoint resume từ /kaggle/working hoặc /kaggle/input
resume_ckpt_path = None
if RESUME_MODE:
    if RESUME_MODE != "auto" and Path(RESUME_MODE).exists():
        resume_ckpt_path = Path(RESUME_MODE).resolve()
    else:
        if (CKPT_DIR / "latest_v9_checkpoint.json").exists():
            resume_ckpt_path = (CKPT_DIR / "latest_v9_checkpoint.json").resolve()
        elif Path("/kaggle/input").exists():
            candidates = []
            for root, _, files in os.walk("/kaggle/input"):
                for fn in ("latest_v9_checkpoint.json", "best_v9_checkpoint.json"):
                    if fn in files:
                        candidates.append(Path(root) / fn)
                if "best_v9_weights.npz" in files and not (WORK_OUT / "best_v9_weights.npz").exists():
                    shutil.copy2(Path(root) / "best_v9_weights.npz", WORK_OUT / "best_v9_weights.npz")
            if candidates:
                candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                resume_ckpt_path = candidates[0].resolve()

if resume_ckpt_path is not None:
    print(f"[RESUME] Phát hiện checkpoint V9 để train nối tiếp: {resume_ckpt_path}")
else:
    print("[FRESH START] Khởi chạy V9 CMA-ES từ theta0 = 0 (100% V8.5-Core).")

train_cmd = [
    sys.executable,
    "-u",
    str(SRC_DIR / "train_v9_cmaes.py"),
    "--generations", str(GENERATIONS),
    "--pop-size", str(POP_SIZE),
    "--sigma0", str(SIGMA0),
    "--train-steps-min", str(TRAIN_STEPS_MIN),
    "--train-steps-max", str(TRAIN_STEPS_MAX),
    "--val-every", str(VAL_EVERY),
    "--val-steps", str(VAL_STEPS),
    "--num-workers", str(NUM_WORKERS),
    "--max-hours", str(MAX_HOURS),
    "--seed", str(SEED),
    "--scenarios-dir", str(SCENARIOS_ROOT),
    "--checkpoint-dir", str(CKPT_DIR),
    "--best-weights-out", str(WORK_OUT / "best_v9_weights.npz"),
]
if resume_ckpt_path is not None:
    train_cmd.extend(["--resume", str(resume_ckpt_path)])

print("Running V9 CMA-ES trainer:", " ".join(train_cmd))
proc = subprocess.Popen(
    train_cmd,
    cwd=str(RUN_CWD),
    env=env_sub,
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
    raise RuntimeError(f"train_v9_cmaes.py exited with non-zero code {ret_code}")
"""

    cell_export = """# 3. Tự động đóng gói trọng số tốt nhất thành `kaggle_submission_v9.ipynb` & chạy smoke-test
build_cmd = [
    sys.executable,
    "-u",
    str(SRC_DIR / "build_and_test_notebook_v9.py"),
    "--weights", str(WORK_OUT / "best_v9_weights.npz"),
    "--out", str(WORK_OUT / "kaggle_submission_v9.ipynb"),
]
subprocess.run(build_cmd, cwd=str(RUN_CWD), env=env_sub, check=True)

print("\\n=== DANH SÁCH FILE KẾT QUẢ TRONG WORK_OUT ===")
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
