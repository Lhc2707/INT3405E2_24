#!/usr/bin/env python3
"""Instant Live Progress & Val-OOD Inspector for V9 CMA-ES (`check_v9_progress.py`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from my_policy_v9 import V9_PARAM_SPECS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect live V9 CMA-ES training progress and Val-OOD gains.")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints_v9")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.is_absolute():
        parts = ckpt_dir.parts
        if parts and parts[0].lower() == PROJECT_ROOT.name.lower():
            ckpt_dir = (PROJECT_ROOT.parent / ckpt_dir).resolve()
        else:
            ckpt_dir = (PROJECT_ROOT / ckpt_dir).resolve()

    latest_path = ckpt_dir / "latest_v9_checkpoint.json"
    best_path = ckpt_dir / "best_v9_checkpoint.json"
    hist_path = ckpt_dir / "train_v9_history.jsonl"

    if not latest_path.exists():
        print(f"[CHƯA CÓ CHECKPOINT V9] Không tìm thấy {latest_path}. Hãy đợi Gen 001 hoàn tất.")
        return

    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    cur_gen = int(latest.get("gen", 0))
    sigma = float(latest.get("cma_state", {}).get("sigma", 0.0))
    best_val_loss = float(latest.get("best_val_loss", 0.0))
    best_val_gen = int(latest.get("best_val_gen", 0))
    peak_ram = float(latest.get("peak_ram_mb", 0.0))

    print("=" * 96)
    print(f" V9 CONTEXTUAL CMA-ES LIVE DASHBOARD | Dir: {ckpt_dir}")
    print("=" * 96)
    print(f" Thế hệ hiện tại : Gen {cur_gen:03d} | Bước nhảy sigma = {sigma:.4f} | Peak RAM = {peak_ram:.0f} MB")
    if best_val_gen > 0:
        print(f" Kỷ lục Val OOD  : Gen {best_val_gen:03d} | J_val(m) = {best_val_loss:+.5f} (ĐÃ VƯỢT V8.5-Core!)")
    else:
        print(" Kỷ lục Val OOD  : Đang neo tại V8.5-Core (theta=0) hoặc chưa tới kỳ chấm Val")

    if hist_path.exists():
        rows = [json.loads(line) for line in hist_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tot_min = sum(float(r.get("gen_seconds", 0.0)) for r in rows) / 60.0
        print(f" Tổng thời gian train các thế hệ đã xong: {tot_min:.1f} phút ({len(rows)} dòng log)")

        val_rows = [r for r in rows if r.get("val_eval") is not None]
        if val_rows:
            print("\n--- LỊCH SỬ ĐIỂM KIỂM ĐỊNH VAL OOD (8 KỊCH BẢN ẨN SO VỚI V8.5-Core) ---")
            print(
                f" {'Gen':>4} | {'J_val(m)':>10} | {'Mean % vs V8.5':>15} | {'Raw % vs V8.5':>14} | "
                f"{'Kaggle/step':>12} | {'Ref V8.5':>12} | {'Max Lùi':>9} | {'Kết quả'}"
            )
            print("-" * 96)
            for r in val_rows:
                ve = r["val_eval"]
                vf = ve["val_fit"]
                mark = "★ KỶ LỤC MỚI" if ve.get("improved") else "-"
                p_loss = float(vf.get("physical_loss", vf["loss"]))
                print(
                    f" {int(r['gen']):04d} | {p_loss:+10.5f} | {100.0 * vf['mean_rel']:+14.3f}% | "
                    f"{100.0 * vf['rel_raw']:+13.3f}% | {vf['mean_kaggle_per_step']:12.6f} | "
                    f"{vf['ref_mean_kaggle_per_step']:12.6f} | {100.0 * vf['max_regress_rel']:+8.3f}% | {mark}"
                )

    if best_path.exists():
        best = json.loads(best_path.read_text(encoding="utf-8"))
        vm = best.get("val_metrics", {})
        per_rel = vm.get("per_scenario_rel", {})
        per_loss = best.get("val_per_scenario_loss", {})
        ref_losses = latest.get("val_ref_losses", {})
        if per_rel:
            print(f"\n--- CHI TIẾT 8 KỊCH BẢN VAL OOD CỦA BẢN TỐT NHẤT (Gen {best.get('gen', 0):03d}) ---")
            print(f" {'Scenario':<28} | {'V8.5-Core':>14} | {'V9 Best (m)':>14} | {'Cải thiện (%)':>14}")
            print("-" * 78)
            for sc in sorted(per_rel.keys()):
                print(
                    f" {sc:<28} | {float(ref_losses.get(sc, 0.0)):14.6f} | "
                    f"{float(per_loss.get(sc, 0.0)):14.6f} | {100.0 * float(per_rel[sc]):+13.3f}%"
                )

        th_map = best.get("theta_by_name", {})
        if th_map:
            print(f"\n--- {len(V9_PARAM_SPECS)} TRỌNG SỐ NGỮ CẢNH V9 TỐT NHẤT (Gen {best.get('gen', 0):03d}) ---")
            print(f" {'Tên trọng số':<26} | {'Núm V8.5 đích':<24} | {'Ngữ cảnh':<14} | {'Gain':>6} | {'Theta*':>10}")
            print("-" * 92)
            for name, knob, ctx_name, gain, _desc in V9_PARAM_SPECS:
                print(f" {name:<26} | {knob:<24} | {ctx_name:<14} | {gain:6.2f} | {float(th_map.get(name, 0.0)):+10.4f}")
    print("=" * 96)


if __name__ == "__main__":
    main()
