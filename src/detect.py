#!/usr/bin/env python3
"""
腳本: src/detect.py
=============================================================================
功能:
砂石車/卡車車斗帆布覆蓋合規性推論判定系統 (支援 V1 / V2 版本切換)
- 透過 --exp v1 或 --exp v2 (預設 v2) 自動對應各自權重與預設測試目錄。
- 視覺化標註成果：🟢 綠框 (Covered) / 🔴 紅框 (UNCOVERED) + 狀態橫幅。
- 自動導出結構化 CSV 合規統計報表。
=============================================================================
"""

import argparse
import csv
import io
import sys
from pathlib import Path
import cv2
from tqdm import tqdm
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
    parser = argparse.ArgumentParser(description="砂石車車斗帆布覆蓋合規性推論系統")
    parser.add_argument(
        "--exp",
        choices=["v1", "v2"],
        default="v2",
        help="選擇實驗版本: v1 (先增強後分割) 或 v2 (先分割後增強，預設)",
    )
    parser.add_argument("--input", type=str, default=None, help="輸入圖片路徑或資料夾")
    parser.add_argument("--weights", type=str, default=None, help="自訂模型權重檔路徑")
    parser.add_argument("--output_dir", type=str, default=None, help="結果輸出目錄")
    parser.add_argument("--conf", type=float, default=0.30, help="信心度門檻 (預設: 0.30)")
    parser.add_argument("--device", type=str, default="0", help="推論硬體裝置 (例如 0 或 cpu)")
    return parser.parse_args()


def main():
    args = parse_args()
    exp_dir = EXP_MAP[args.exp]

    input_path = Path(args.input).resolve() if args.input else (exp_dir / "dataset" / "test" / "images").resolve()
    weights_path = Path(args.weights).resolve() if args.weights else (exp_dir / "weights" / "best.pt").resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else (exp_dir / "runs" / "eval_test").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f" 🚀 啟動帆布覆蓋合規性推論系統 — 版本: {args.exp.upper()} ({exp_dir.name})")
    print(f" 模型權重 : {weights_path}")
    print(f" 輸入來源 : {input_path}")
    print(f" 輸出目錄 : {output_dir}")
    print(f" 信心門檻 : {args.conf}")
    print("=" * 72)

    if not weights_path.exists():
        print(f"[Error] 權重檔案不存在: {weights_path}")
        sys.exit(1)

    model = YOLO(str(weights_path))

    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if input_path.is_file():
        image_files = [input_path]
    elif input_path.is_dir():
        image_files = sorted([p for p in input_path.iterdir() if p.suffix.lower() in valid_exts])
    else:
        print(f"[Error] 輸入路徑不存在: {input_path}")
        sys.exit(1)

    if not image_files:
        print(f"[Warning] 於 {input_path} 未找到任何有效影像。")
        sys.exit(0)

    csv_path = output_dir / "tarp_compliance_summary.csv"
    csv_rows = []

    for img_p in tqdm(image_files, desc=f"執行 {args.exp.upper()} 推論"):
        img = cv2.imread(str(img_p))
        if img is None:
            continue

        results = model.predict(source=img, conf=args.conf, device=args.device, verbose=False)
        res = results[0]
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else []
        clses = res.boxes.cls.cpu().numpy() if res.boxes is not None else []
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else []

        annotated = img.copy()
        h, w = annotated.shape[:2]

        has_uncovered = False
        has_covered = False
        max_conf = float(max(confs)) if len(confs) > 0 else 0.0

        for box, cls_id, conf_val in zip(boxes, clses, confs):
            x1, y1, x2, y2 = map(int, box)
            cls_id = int(cls_id)

            if cls_id == 0:
                color = (0, 200, 0)
                label = f"Covered {conf_val * 100:.1f}%"
                has_covered = True
            else:
                color = (0, 0, 255)
                label = f"UNCOVERED {conf_val * 100:.1f}%"
                has_uncovered = True

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(
                annotated, label, (x1 + 3, max(th + 2, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
            )

        if has_uncovered:
            status = "NON_COMPLIANT"
            banner_text = f"[{args.exp.upper()} VIOLATION] Uncovered Bed Detected"
            banner_color = (0, 0, 220)
        elif has_covered:
            status = "COMPLIANT"
            banner_text = f"[{args.exp.upper()} COMPLIANT] Tarp Properly Covered"
            banner_color = (0, 160, 0)
        else:
            status = "NONE"
            banner_text = f"[{args.exp.upper()} IDLE] No Dump Bed Detected"
            banner_color = (80, 80, 80)

        cv2.rectangle(annotated, (0, 0), (w, 36), banner_color, -1)
        cv2.putText(annotated, banner_text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

        cv2.imwrite(str(output_dir / f"pred_{img_p.name}"), annotated)
        csv_rows.append({
            "filename": img_p.name,
            "compliance_status": status,
            "detected_targets": len(boxes),
            "max_confidence": round(max_conf, 4),
        })

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "compliance_status", "detected_targets", "max_confidence"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print("=" * 72)
    print(f" [DONE] {args.exp.upper()} 推論完成！報表: {csv_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
