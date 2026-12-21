# 砂石車車斗帆布覆蓋辨識系統 (Dump Truck Tarp Coverage Detection)

本專案利用 **YOLOv8n** 物件偵測模型，針對高角度俯視與多視角卡車影像，定位**砂石車／卡車車斗**並判斷上方**「帆布是否覆蓋完整」**，並提供簡易的 Flask Web 圖片檢測介面，供使用者上傳圖片進行 V1／V2 模型比對與人員複核。

---

## 🎯 核心辨識類別 (Class Definitions)

原始開源資料集的 4 個細分類別已統一收斂為 2 大核心狀態（共 1,070 個原始車斗標註）：

| 類別 ID | 類別名稱 | 意義說明 | 畫面標註邊框 | 系統判定 |
| :---: | :--- | :--- | :---: | :---: |
| **`0`** | **`covered`** | 帆布覆蓋完整（含正常裝載與超載有蓋） | 🟢 綠色框 | **[COMPLIANT] 合格** |
| **`1`** | **`uncovered`** | 帆布覆蓋不完全或未蓋帆布、砂石外露 | 🔴 紅色框 | **[VIOLATION] 違規** |

---

## 📊 V1 vs V2 實驗對照與模型表現

V1 與 V2 共用相同的 **822 張去重純原圖**（Roboflow 開源卡車圖庫 767 張 ＋ 高角度俯視實拍影像 55 張），核心差異在於 **資料增強與分割的順序**：

| 比較項目 | V1（先增強 ➔ 後分割） | V2（先分割 ➔ 後增強，零洩漏） |
| :--- | :---: | :---: |
| **建集流程** | 全體 3x 增強後隨機切分 | 822 張先分組與 70/20/10 切分，僅 Train 做 3x 增強 |
| **資料集規模** | 2,731 張（Train 1,917 / Val 546 / Test 268） | 1,976 張（Train 1,731 / Val 164 / Test 81） |
| **驗證集同源洩漏率** | 88.6%（484 / 546） | **0.0%**（純原圖） |
| **訓練設定** | 25 Epochs（沿用舊權重微調，預設 `erasing=0.4`） | 50 Epochs（從 `yolov8n.pt` 乾淨重訓，`erasing=0.0`，`close_mosaic=10`，取第 39 輪最佳權重） |
| **Val Precision** | 87.90% | 80.31% |
| **Val Recall** | 91.00% | 63.41% |
| **Val mAP@50** | 95.36%（含跨集洩漏虛高） | **71.42%**（零洩漏真實表現） |
| **Val mAP@50-95** | 73.41% | 40.89% |
| **Test mAP@50（81 張純原圖）** | — | **67.46%**（+TTA: 68.80%） |
| **高角度俯視盲測（15 張未見原圖）** | — | **車斗檢出率 100%（15/15）、判定準確率 93.3%（14/15）** |

* **單張推論速度**：約 **1.5 ms**（NVIDIA RTX 4060，模型大小 6.5 MB）
* **預設推論門檻**：`conf = 0.30`（搭配人員複核流程，在避免漏抓違規車與控制誤報之間取得平衡）
* 詳細對比數據請見 [experiments/V1_VS_V2_COMPARISON.md](experiments/V1_VS_V2_COMPARISON.md) 與實測對比圖 [v1_vs_v2_visual_proof/](v1_vs_v2_visual_proof/)。

---

## 📁 專案目錄結構

```text
dump-truck-tarp/
├── experiments/                      # 雙版本對照實驗區（V1 vs V2）
│   ├── v1_aug_before_split/          # 【第一版】先增強後分割（2,731 張）
│   ├── v2_split_before_aug/          # 【第二版】先分割後增強（1,976 張，零洩漏）
│   ├── V1_VS_V2_COMPARISON.md        # V1 vs V2 對比實驗報告
│   └── v1_vs_v2_metrics.json         # 對比指標 JSON 數據
├── src/                              # 主線程式碼（支援 --exp v1 / v2 切換）
│   ├── build_v2_dataset.py           # 建立「先分割 ➔ 後增強」無洩漏 V2 資料集
│   ├── train.py                      # 模型訓練主程式（預設 --exp v2）
│   ├── detect.py                     # 批次推論與 CSV 報表導出
│   ├── compare_versions.py           # 執行 V1 vs V2 對比並更新報告
│   ├── app_demo.py                   # Flask Web 圖片檢測展示系統（支援 V1 / V2 切換）
│   └── tools/                        # 輔助與資料篩選工具
├── v1_vs_v2_visual_proof/            # V1 vs V2 同圖實測對比圖片
├── archive/                          # 早期版本與開發封存紀錄
├── pyproject.toml / uv.lock
└── README.md
```

---

## 🚀 執行方式

### 1. 建立 V2「先分割後增強」資料集
```bash
.venv\Scripts\python.exe src/build_v2_dataset.py
```

### 2. 執行模型訓練
```bash
# 訓練 V2（預設從 yolov8n.pt 乾淨訓練 50 Epochs）
.venv\Scripts\python.exe src/train.py --exp v2 --epochs 50

# 如需重訓 V1
.venv\Scripts\python.exe src/train.py --exp v1
```

### 3. 執行圖片批次推論
```bash
# 使用 V2 模型測試純原圖測試集
.venv\Scripts\python.exe src/detect.py --exp v2 --device 0

# 指定圖片資料夾推論
.venv\Scripts\python.exe src/detect.py --exp v2 --input <圖片資料夾路徑> --device 0
```

### 4. 執行 V1 vs V2 對比評估
```bash
.venv\Scripts\python.exe src/compare_versions.py
```

### 5. 啟動 Web 圖片檢測展示網站
```bash
.venv\Scripts\python.exe src/app_demo.py
```
開啟瀏覽器訪問 `http://127.0.0.1:5000`，即可上傳圖片或點選快速範例（A：帆布覆蓋不完全／B：帆布覆蓋完整），切換 V1／V2 模型與調整信心度門檻查看判定結果。
