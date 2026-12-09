# 📁 現役唯一標準資料集說明 (dataset/)

本資料夾為專案**現行訓練與驗證的唯一標準資料集**，由 [`data.yaml`](data.yaml) 配置，主線訓練腳本 [`src/train.py`](../src/train.py) 會直接讀取此處進行模型微調。完整現況指標與來源溯源請參閱根目錄 [專案現況與進度完整說明報告 (PROJECT_STATUS.md)](../PROJECT_STATUS.md)。

---

## 📊 一、資料夾架構與張數統計 (總計 2,731 張)

```text
dataset/
├── train/                        # 核心訓練集 (1,917 張)
│   ├── images/                   # 影像圖檔 (.jpg)
│   └── labels/                   # YOLO 標註文字檔 (.txt)
├── valid/                        # 驗證集 (546 張)
│   ├── images/                   # 影像圖檔 (.jpg)
│   └── labels/                   # YOLO 標註文字檔 (.txt)
├── test/                         # 獨立測試集 (268 張)
│   ├── images/                   # 影像圖檔 (.jpg)
│   └── labels/                   # YOLO 標註文字檔 (.txt)
├── raw_overhead_57/              # 台灣真實路況俯視圖原始備份 (57 張)
│   ├── *.jpg / *.png             # 原始高難度俯視影像
│   └── *.txt                     # 人工校驗標準標註
└── data.yaml                     # YOLOv8 格式標準配置文件
```

---

## 🔍 二、各子資料夾詳細說明與來源

| 子資料夾路徑 | 圖片數量 | 標註數量 | 來源構成與說明 |
| :--- | :---: | :---: | :--- |
| **`train/images`** | **1,917 張** | 1,917 份 | **核心訓練集**：<br>• 1,871 張來自 Roboflow 3x 增強集（翻轉、旋轉、微調對比）<br>• 46 張來自真實路況俯視圖（分層抽樣 Train 組） |
| **`valid/images`** | **546 張** | 546 份 | **訓練驗證集**（用於每個 Epoch 評估 mAP 並自動存取最優權重）：<br>• 535 張來自 Roboflow 驗證集<br>• 11 張來自真實路況俯視圖（分層抽樣 Val 組） |
| **`test/images`** | **268 張** | 268 份 | **最終基準測試集**（未參與模型訓練）：<br>• 用於公正評估模型泛化能力與最終 Benchmark 報表輸出 |
| **`raw_overhead_57/`** | **57 張** | 57 份 | **真實俯視路況原始圖檔備份**：<br>• 專門應對台灣路口監視器視角的高難度真實樣本（50 未蓋 / 7 蓋好） |

---

## 📷 三、57 張台灣真實路況俯視圖專題說明 (`raw_overhead_57/`)

* **建立背景**：監視器多架設於高桿或天橋上，呈現大角度俯視，路面常有斑駁標線、反光、土石與柏油路面色澤相近等干擾。
* **分層抽樣策略 (Stratified Split)**：
  57 張真實影像標註包含 50 張 `uncovered`（違規未蓋）與 7 張 `covered`（合格蓋好）。為了避免隨機切分造成驗證集偏差，嚴格採 8:2 分層抽樣融入主資料集：
  * **Train 組 (46 張)**：40 張 uncovered + 6 張 covered（存於 `train/`）
  * **Val 組 (11 張)**：10 張 uncovered + 1 張 covered（存於 `valid/`）
* **獨立實測指令**：
  ```bash
  .venv\Scripts\python.exe src/detect.py --input dataset/raw_overhead_57 --output_dir runs/eval_overhead --device 0
  ```
  實測檢出率高達 **98.2% (56/57)**，成果圖與 CSV 報表輸出至 [`runs/eval_overhead/`](../runs/eval_overhead/)。

---

## 🏷️ 四、標註類別定義 (YOLO 格式)

標註格式為標準 YOLO 歸一化座標：`<class_id> <x_center> <y_center> <width> <height>`

| 類別 ID | 類別名稱 | 意義說明 | 畫面標註框 | 系統判定 |
| :---: | :--- | :--- | :---: | :---: |
| **`0`** | **`covered`** | 帆布完整覆蓋車斗（含正常平整覆蓋與裝載微凸覆蓋） | 🟢 綠色框 | **[COMPLIANT] 合格** |
| **`1`** | **`uncovered`** | 車斗裸露、未蓋帆布、砂石土方外露 | 🔴 紅色框 | **[VIOLATION] 違規** |

---

## ❓ 五、圖片數量解答：為何 Train 有 1,900 多張？

1. **原始基底原圖**：去重後實際為 **767 張**（包含現場拍攝約 260 張、通訊軟體照片 157 張與圖庫擴充 358 張，詳見 [`archive/02_curation_pool_767/`](../archive/02_curation_pool_767/)）。
2. **Roboflow 3x 增強**：在 Roboflow 匯出時啟動了資料增強（隨機翻轉、色調調整、輕微裁切），每張原圖產生 2~3 張變體，總量達 2,674 張。
3. **切分與融入俯視圖**：依 70%/20%/10% 切分，加上 46 張俯視圖訓練樣本，使 `dataset/train/` 達到 **1,917 張**。
