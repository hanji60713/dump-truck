#!/usr/bin/env python3
"""
腳本: src/train.py
=============================================================================
功能:
一鍵啟動 YOLOv8 砂石車車斗帆布覆蓋合規性模型 GPU 訓練主程式
- 支援透過 --exp 獨立選擇訓練版本，完全不互相覆蓋：
  * --exp v2 (預設): experiments/v2_split_before_aug (先分割後增強・無洩漏版)
    從 COCO 預訓練 yolov8n.pt 乾淨起步，關閉有害 erasing/randaugment 增強。
  * --exp v1: experiments/v1_aug_before_split (先增強後分割・第一版原方案)
- 訓練完畢自動將最佳權重同步至 experiments/<exp_dir>/weights/best.pt。
=============================================================================
"""

import argparse
import io
import shutil
import sys
from pathlib import Path
import torch
from ultralytics import YOLO

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXP_MAP = {
    "v1": PROJECT_ROOT / "experiments" / "v1_aug_before_split",
    "v2": PROJECT_ROOT / "experiments" / "v2_split_before_aug",
}


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 雙版本對照訓練主程式")
    parser.add_argument(
        "--exp",
        choices=["v1", "v2"],
        default="v2",
        help="選擇訓練實驗版本: v1 (先增強後分割) 或 v2 (先分割後增強，預設)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="訓練輪次 (v2 預設 50, v1 預設 25)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (預設 16)")
    parser.add_argument("--imgsz", type=int, default=640, help="輸入影像尺寸 (預設 640)")
    return parser.parse_args()


def main():
    args = parse_args()
    exp_dir = EXP_MAP[args.exp]
    yaml_path = (exp_dir / "dataset" / "data.yaml").resolve()
    runs_dir = (exp_dir / "runs").resolve()
    target_weights = (exp_dir / "weights" / "best.pt").resolve()

    if not yaml_path.exists():
        print(f"[Error] 找不到資料集配置檔: {yaml_path}")
        if args.exp == "v2":
            print("請先執行: .venv\\Scripts\\python.exe src\\build_v2_dataset.py")
        sys.exit(1)

    cuda_available = torch.cuda.is_available()
    device = 0 if cuda_available else "cpu"

    coco_candidates = [
        PROJECT_ROOT / "archive" / "04_weights_archive" / "yolov8n.pt",
        PROJECT_ROOT / "yolov8n.pt",
    ]
    coco_base = next((p for p in coco_candidates if p.exists()), "yolov8n.pt")

    if args.exp == "v2":
        base_weights = coco_base
        epochs = args.epochs if args.epochs is not None else 50
        train_kwargs = dict(
            epochs=epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=2,
            device=device,
            project=str(runs_dir),
            name="train",
            exist_ok=True,
            cos_lr=True,
            patience=15,
            seed=42,
            erasing=0.0,
            auto_augment=None,
            hsv_h=0.01,
            hsv_s=0.45,
            hsv_v=0.30,
            degrees=5.0,
            translate=0.1,
            scale=0.4,
            perspective=0.0003,
            fliplr=0.5,
            flipud=0.0,
            mosaic=0.8,
            close_mosaic=10,
            plots=True,
            verbose=True,
        )
    else:
        base_weights = target_weights if target_weights.exists() else coco_base
        epochs = args.epochs if args.epochs is not None else 25
        train_kwargs = dict(
            epochs=epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=2,
            device=device,
            project=str(runs_dir),
            name="train",
            exist_ok=True,
            lr0=0.002,
            lrf=0.01,
            plots=True,
            verbose=True,
        )

    print("=" * 72)
    print(f" [TRAIN] 啟動 YOLOv8n 訓練 — 實驗版本: {args.exp.upper()} ({exp_dir.name})")
    print(f" 運算裝置     : {torch.cuda.get_device_name(0) if cuda_available else 'CPU'}")
    print(f" 資料集配置   : {yaml_path}")
    print(f" 初始基底權重 : {base_weights}")
    print(f" 訓練輪次     : {epochs} Epochs | imgsz={args.imgsz} | batch={args.batch}")
    print("=" * 72)

    model = YOLO(str(base_weights))
    model.train(data=str(yaml_path), **train_kwargs)

    stray_w = PROJECT_ROOT / "weights"
    if stray_w.exists():
        shutil.rmtree(stray_w, ignore_errors=True)

    best_out = runs_dir / "train" / "weights" / "best.pt"
    if best_out.exists():
        target_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_out, target_weights)
        print("=" * 72)
        print(f" [SUCCESS] {args.exp.upper()} 模型訓練完成！")
        print(f" 訓練日誌與圖表 : {runs_dir / 'train'}")
        print(f" 正式部署權重   : {target_weights}")
        print("=" * 72)
    else:
        print(f"[Warning] 未能在 {best_out} 找到最佳權重。")


if __name__ == "__main__":
    main()
