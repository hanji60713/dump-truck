# 📈 模型訓練日誌與評估成果圖庫 (runs/)

本資料夾集中存放所有 YOLOv8 模型的**訓練記錄曲線、混淆矩陣、驗證批次圖以及推論判定結果影像**。

---

## 📁 目錄結構與成果圖說明

```text
runs/
├── train/                        # 現役 V2 模型訓練輸出 (由 src/train.py 產生)
│   ├── weights/                  # 訓練過程中保存的 best.pt 與 last.pt
│   ├── confusion_matrix.png      # 混淆矩陣圖 (分析 covered vs uncovered 誤判率)
│   ├── results.png               # 訓練收斂曲線 (Loss, Precision, Recall, mAP50, mAP50-95)
│   ├── PR_curve.png              # Precision-Recall 權衡曲線
│   ├── F1_curve.png              # F1-Score 曲線
│   └── val_batch*.jpg            # 驗證集標註與預測對比圖
├── eval_test/                    # 測試集推論成果 (268 張圖 + 報表)
│   ├── *.jpg                     # 標註判定結果圖 (🟢 綠框 合規 / 🔴 紅框 違規)
│   └── evaluation_summary.csv    # 逐張圖片信心度、類別與判定結果詳細報表
├── eval_overhead/                # 台灣真實路況俯視圖推論成果 (114 張影像與成果)
│   ├── *.jpg                     # 57 張俯視圖判定結果圖 (檢出率 98.2%)
│   └── evaluation_summary.csv    # 俯視圖推論統計報表
└── archive/                      # 舊版訓練日誌與早期推論成果封存
```

---

## 📊 如何重新產生各項成果

1. **重新訓練並產出訓練日誌圖**：
   ```bash
   .venv\Scripts\python.exe src/train.py
   ```
2. **重新評估測試集並輸出成果圖與 CSV**：
   ```bash
   .venv\Scripts\python.exe src/detect.py --input dataset/test/images --output_dir runs/eval_test --device 0
   ```
3. **重新評估真實路況 57 張俯視圖**：
   ```bash
   .venv\Scripts\python.exe src/detect.py --input dataset/raw_overhead_57 --output_dir runs/eval_overhead --device 0
   ```
