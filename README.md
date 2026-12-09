# 卡車車斗帆布覆蓋合規性判定專案 (Dump Truck Tarp Coverage Detection)

本專案專注於利用 **YOLOv8 深度學習神經網絡**，針對道路與路口監視器影像，即時精準判定**砂石車/卡車車斗上方「帆布是否有蓋好」**。

> 📄 **專案完整進度報告**：請參閱 [專案現況與進度完整說明報告 (PROJECT_STATUS.md)](PROJECT_STATUS.md) 查閱完整 V1/V2 Benchmark、真實俯視樣本評估數據與架構全覽。

---

## 🎯 核心辨識類別 (Class Definitions)

模型直接針對車斗區域框選並分類為兩大合規狀態：

| 類別 ID | 類別名稱 | 意義說明 | 畫面標註邊框 | 狀態判決 |
| :---: | :--- | :--- | :---: | :---: |
| **`0`** | **`covered`** | 帆布完整覆蓋車斗（含正常裝載與超載有蓋） | 🟢 綠色框 | **[COMPLIANT] 合格** |
| **`1`** | **`uncovered`** | 車斗裸露、未蓋帆布、砂石土石外露（違規） | 🔴 紅色框 | **[VIOLATION] 違規** |

---

## 📊 模型訓練成果與指標 (NVIDIA RTX 4060 GPU 加速)

### 🌟 V2 最新模型 (Domain Fine-Tuning 領域融合微調)
融合原資料集與 57 張真實台灣路況俯視圖進行分層抽樣微調，**mAP@50 飆升至 95.3%**：

* **訓練資料量**：2,731 張影像（Train: 1,917 張 / Val: 546 張 / Test: 268 張）
* **單張推論延遲**：約 **1.5 毫秒**（~660 FPS 極高即時性）
* **核心權重**：[`weights/best.pt`](weights/best.pt)

| 評估類別 | 實例數 (Instances) | 精確率 (Precision) | 召回率 (Recall) | **mAP@50 (核心指標)** | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **總體平均 (All V2)** | **687** | **87.9%** (+2.9%) | **91.0%** (+4.6%) | **🔥 95.3% (+3.1%)** | **73.4% (+4.5%)** |
| 🟢 **`covered` (帆布蓋好)** | 323 | 88.9% | 94.1% | **🌟 97.2% (+3.3%)** | 77.1% |
| 🔴 **`uncovered` (未蓋好)** | 364 | 86.9% | 87.9% | **🌟 93.5% (+3.0%)** | 69.7% |

<details>
<summary>點擊展開：查看 V1 基準模型表現 (mAP@50: 92.2%)</summary>

| 評估類別 | 實例數 (Instances) | 精確率 (Precision) | 召回率 (Recall) | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **總體平均 (All V1)** | 676 | 85.0% | 86.4% | 92.2% | 68.9% |
| 🟢 `covered` | 322 | 85.8% | 89.8% | 93.9% | 73.2% |
| 🔴 `uncovered` | 354 | 84.1% | 83.1% | 90.5% | 64.6% |

</details>

---

## 📁 專案目錄結構 (雙版本對照架構：V1 先增強後分割 vs V2 先分割後增強)

```text
dump-truck-tarp/
├── experiments/                      # ⭐ 雙版本獨立實驗區（結構完全對稱，方便日後對比）
│   ├── v1_aug_before_split/          # 【第一版】先增強後分割（Roboflow 3x 增強後切分，2,731 張）
│   │   ├── dataset/                  # 第一版資料集與 data.yaml（含 raw_overhead_57）
│   │   ├── weights/best.pt           # 第一版權重（帳面 mAP50=95.3%，含跨集合增強重疊）
│   │   └── runs/                     # train/, eval_test/, eval_overhead/
│   ├── v2_split_before_aug/          # 【第二版】先分割後增強（822 張原圖先 70/20/10 分割，僅增強 Train）
│   │   ├── dataset/                  # 第二版無洩漏資料集（Train 1,731 / Val 164 / Test 81 純原圖）
│   │   ├── weights/best.pt           # 第二版無洩漏權重（從 COCO yolov8n.pt 乾淨訓練）
│   │   └── runs/                     # train/, eval_test/
│   ├── V1_VS_V2_COMPARISON.md        # 📊 自動產出的 V1 vs V2 公平對比實驗報告
│   └── v1_vs_v2_metrics.json         # 對比指標 JSON 原始數據
├── src/                              # 共用主線程式碼（全面支援 --exp v1 / v2 切換）
│   ├── build_v2_dataset.py           # 一鍵建立「先分割 ➔ 後增強」無洩漏第二版資料集
│   ├── train.py                      # 一鍵訓練主程式（預設 --exp v2）
│   ├── detect.py                     # 一鍵推論與 CSV 報表導出（支援 --exp v1 / v2）
│   ├── compare_versions.py           # 一鍵執行 V1 vs V2 公平對比並更新報告
│   ├── app_demo.py                   # Web 視覺化即時展示系統（內建 V1 / V2 下拉即時比對）
│   └── tools/                        # 輔助與挑圖工具
├── archive/                          # 📦 完整保留所有歷史研發歷程（01~05 封存）
├── pyproject.toml / uv.lock
└── README.md
```

---

## 🚀 執行方式

### 1. 建立第二版「先分割後增強」資料集 (`src/build_v2_dataset.py`)
```bash
.venv\Scripts\python.exe src/build_v2_dataset.py
```

### 2. 執行模型訓練 (`src/train.py`)
```bash
# 訓練第二版（先分割後增強，預設從 COCO yolov8n.pt 乾淨訓練 50 Epochs）
.venv\Scripts\python.exe src/train.py --exp v2 --epochs 50

# 如需重訓第一版
.venv\Scripts\python.exe src/train.py --exp v1
```

### 3. 執行帆布合規性推論判定 (`src/detect.py`)
```bash
# 使用第二版模型測試第二版純原圖測試集
.venv\Scripts\python.exe src/detect.py --exp v2 --device 0

# 使用第一版模型推論指定目錄
.venv\Scripts\python.exe src/detect.py --exp v1 --input <圖片資料夾路徑> --device 0
```

### 4. 一鍵執行 V1 vs V2 公平對比 (`src/compare_versions.py`)
```bash
.venv\Scripts\python.exe src/compare_versions.py
```

### 5. 啟動 Web 視覺化互動 DEMO (`src/app_demo.py`)
```bash
.venv\Scripts\python.exe src/app_demo.py
```
* 開啟瀏覽器訪問 `http://127.0.0.1:5000`，可在左側選單直接切換 **V2（先分割後增強）** 與 **V1（先增強後分割）** 即時比對同一張圖片的判定結果。

---

## 📝 專案說明與重構歷程
完整指標對照、目錄整理與腳本序號細節，請參閱：
* [專案現況與進度完整說明報告 (PROJECT_STATUS.md)](PROJECT_STATUS.md)
* [專案重構記錄 (archive/REFACTORING_LOG.md)](archive/REFACTORING_LOG.md)
