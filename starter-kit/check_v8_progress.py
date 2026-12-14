#!/usr/bin/env python3
"""Instant Progress & Val-OOD Score Inspector for V8 CMA-ES (`check_v8_progress.py`).

Safe to run in a second PowerShell terminal WHILE `train_v8_cmaes.py` is actively
running (reads atomic JSON/JSONL checkpoints read-only without touching worker locks).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v8 import V8_PARAM_SPECS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect live V8 CMA-ES training progress and Val-OOD improvements.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_v8", help="Checkpoint directory to inspect.")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.is_absolute():
        parts = ckpt_dir.parts
        if parts and parts[0].lower() == PROJECT_ROOT.name.lower():
            ckpt_dir = (PROJECT_ROOT.parent / ckpt_dir).resolve()
        else:
            ckpt_dir = (PROJECT_ROOT / ckpt_dir).resolve()

    latest_path = ckpt_dir / "latest_v8_checkpoint.json"
    best_path = ckpt_dir / "best_v8_checkpoint.json"
    hist_path = ckpt_dir / "train_v8_history.jsonl"

    if not latest_path.exists():
        print(f"[CHƯA CÓ CHECKPOINT] Không tìm thấy {latest_path}. Hãy đợi ít nhất Gen 001 hoàn tất (~8 phút).")
        return

    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    cur_gen = int(latest.get("gen", 0))
    cma_state = latest.get("cma_state", {})
    sigma = float(cma_state.get("sigma", 0.0))
    best_val_loss = float(latest.get("best_val_loss", 0.0))
    best_val_gen = int(latest.get("best_val_gen", 0))
    peak_ram = float(latest.get("peak_ram_mb", 0.0))

    print("=" * 94)
    print(f" V8 CMA-ES LIVE PROGRESS DASHBOARD | Checkpoint Dir: {ckpt_dir}")
    print("=" * 94)
    print(
        f" Thế hệ hiện tại : Gen {cur_gen:03d} | Bước nhảy sigma = {sigma:.4f} | Peak RAM = {peak_ram:.0f} MB"
    )
    if best_val_gen > 0:
        print(
            f" Kỷ lục Val OOD  : Gen {best_val_gen:03d} | J_val(m) = {best_val_loss:+.5f} (ĐÃ VƯỢT V7-GraphExact!)"
        )
    else:
        print(" Kỷ lục Val OOD  : Chưa vượt mốc z=0 (hoặc chưa tới kỳ chấm Val mỗi 5 thế hệ)")

    # Print Val OOD history table across generations
    if hist_path.exists():
        rows = [json.loads(line) for line in hist_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tot_min = sum(float(r.get("gen_seconds", 0.0)) for r in rows) / 60.0
        print(f" Tổng thời gian train các thế hệ đã xong: {tot_min:.1f} phút ({len(rows)} dòng log)")

        val_rows = [r for r in rows if r.get("val_eval") is not None]
        if val_rows:
            print("\n--- LỊCH SỬ ĐIỂM KIỂM ĐỊNH VAL OOD (8 KỊCH BẢN ẨN, MỖI 5 THẾ HỆ) ---")
            print(
                f" {'Gen':>4} | {'J_val(m)':>10} | {'Mean % vs V7':>13} | {'Raw % vs V7':>12} | "
                f"{'Kaggle/step':>12} | {'Ref V7/step':>12} | {'Max Lùi':>9} | {'Kết quả'}"
            )
            print("-" * 94)
            for r in val_rows:
                ve = r["val_eval"]
                vf = ve["val_fit"]
                mark = "★ KỶ LỤC MỚI" if ve.get("improved") else "-"
                print(
                    f" {int(r['gen']):04d} | {vf['loss']:+10.5f} | {100.0 * vf['mean_rel']:+12.3f}% | "
                    f"{100.0 * vf['rel_raw']:+11.3f}% | {vf['mean_kaggle_per_step']:12.6f} | "
                    f"{vf['ref_mean_kaggle_per_step']:12.6f} | {100.0 * vf['max_regress_rel']:+8.3f}% | {mark}"
                )

    # Print per-scenario breakdown & top moved parameters of best Val checkpoint
    if best_path.exists():
        best = json.loads(best_path.read_text(encoding="utf-8"))
        vm = best.get("val_metrics", {})
        per_rel = vm.get("per_scenario_rel", {})
        per_loss = best.get("val_per_scenario_loss", {})
        ref_losses = latest.get("val_ref_losses", {})

        if per_rel:
            print(f"\n--- CHI TIẾT 8 KỊCH BẢN VAL OOD CỦA BẢN TỐT NHẤT (Gen {best.get('gen', 0):03d}) ---")
            print(f" {'Scenario':<28} | {'V7-GraphExact':>14} | {'V8 Best (m)':>14} | {'Cải thiện (%)':>14}")
            print("-" * 78)
            for sc in sorted(per_rel.keys()):
                v7_l = float(ref_losses.get(sc, 0.0))
                v8_l = float(per_loss.get(sc, 0.0))
                rel_pct = 100.0 * float(per_rel[sc])
                print(f" {sc:<28} | {v7_l:14.6f} | {v8_l:14.6f} | {rel_pct:+13.3f}%")

        dec = best.get("decoded_params", {})
        if dec:
            print(f"\n--- 20 THAM SỐ VẬT LÝ TỐT NHẤT (Gen {best.get('gen', 0):03d} vs Mặc định V7) ---")
            print(f" {'Tham số':<25} | {'Nhóm':<16} | {'Mặc định V7':>12} | {'V8 Tối ưu':>12} | {'Biên [Min, Max]'}")
            print("-" * 94)
            for name, grp, p0, pmin, pmax, _desc in V8_PARAM_SPECS:
                val = float(dec.get(name, p0))
                print(f" {name:<25} | {grp:<16} | {p0:12.4f} | {val:12.4f} | [{pmin}, {pmax}]")
    print("=" * 94)


if __name__ == "__main__":
    main()
