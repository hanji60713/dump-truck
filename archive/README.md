# 📦 專案歷史研發與備份庫 (archive/)

本目錄完整封存了專案歷次研發階段的歷史程式碼、各時期模型訓練資料集以及原始圖片去重篩選池，確保主線工作流保持精簡的同時，所有研究成果均可完整溯源。

---

## 📁 歷史歸檔子目錄總覽

```text
archive/
├── 01_legacy_truck_presence/     # 第一階段：卡車存在性判定系統 (舊車輛偵測與虛擬線圈，421 張連拍圖)
├── 02_curation_pool_767/         # 第二階段精華：767 張去重原始基底圖片池 (無增強純原圖)
├── 03_v1_dataset_backup/         # 第二階段備份：V1 基準資料集備份 (2,674 張 Roboflow 增強圖)
└── history_scripts/              # 歷史階段性演進腳本 (01, 02, 03, 06, 07 號工具)
```

---

## 🔍 各子目錄深度說明

### 1. 第一階段：卡車存在性判定系統 (`01_legacy_truck_presence/`)
* **研發背景**：最早期方案聚焦於「路口是否有卡車」，包含 COCO YOLO 特定車輛偵測（Scheme 1）與道路虛擬線圈（Virtual Loop）觸發機制（Scheme 2）。
* **封存內容**：
  * `data/raw_images/`：舊 421 張監視器連拍原始影像（`frame_000000.jpg` 等）。
  * `dataset/`：舊卡車存在標註資料集（Train 336 / Val 85）。
  * `runs/`：舊微調模型權重、線圈觸發檢測成果圖與 CSV。
  * `src/`：舊演進腳本（`04_detect_truck.py`, `05_prepare_dataset.py`, `06_train_yolo.py`, `07_detect_custom_yolo.py`）。
* **結論**：僅知「有卡車」無法滿足環保執法要求，隨後專案全面升級為「車斗帆布合規判定」，此資產完整封存。

---

### 2. 767 張基底去重純淨原圖池 (`02_curation_pool_767/`)
* **研發背景**：為徹底釐清 Roboflow 3x 增強前的原始圖檔，本專案開發了 [`src/tools/extract_unique_767.py`](../src/tools/extract_unique_767.py)，自動去除 `.rf.<hash>` 後綴，還原出 **767 張 100% 不重複原始影像**。
* **目錄結構**：
  * `images/`：767 張純淨原圖（無旋轉、翻轉或裁切變體）。
  * `labels/`：767 份已轉換為標準 2 類別（0: covered / 1: uncovered）的 YOLO 標註文字檔。
  * `previews/`：153 張已繪製 🟢/🔴 框線的預覽圖，方便縮圖直接肉眼挑圖。
  * `selected/`：供使用者手動挑選感興趣圖片放置的暫存夾。
* **原始圖片來源構成**：
  * **核心現場採集／編號照片（約 252 ~ 267 張）**：您最原始的「300 不到」核心照片庫（未蓋斗 `OT_*` 104 張、蓋好斗 `NT_*` 62 張、相機序號 86 張）。
  * **現場人員通訊照片（157 張）**：`WhatsApp-Image-2025-01-31` 至 `2025-03-08` 現場連拍照片。
  * **網路圖庫與公開檢索（約 358 張）**：Google 爬圖與 Getty Images 專業卡車圖庫。
* **一鍵重新打包工具**：
  若在 `selected/` 放入挑選的圖片，可執行以下腳本以 8:1:1 自動切分成新資料集：
  ```bash
  .venv\Scripts\python.exe src/tools/build_dataset_from_selected.py
  ```

---

### 3. V1 基準資料集備份 (`03_v1_dataset_backup/`)
* **研發背景**：尚未融入 57 張真實台灣路況俯視圖前的早期 V1 獨立資料集完整備份。
* **規格**：總計 2,674 張（Train 1,871 / Val 535 / Test 268）。
* **封存目的**：以該資料集訓練出的首版模型達 mAP@50 = 92.2%（權重存放於 [`weights/archive/best_tarp_v1.pt`](../weights/archive/)）。保留此處供專案研究可重現性（Reproducibility）對照。

---

### 4. 歷史階段性演進腳本 (`history_scripts/`)
* 封存了 01 至 07 號歷史演進腳本（`01_import_and_convert_dataset.py`, `02_train_tarp_yolo.py`, `03_detect_tarp.py`, `06_import_and_build_v2_dataset.py`, `07_train_tarp_v2.py`）。
* 主線工作流現已全面收斂至 `src/train.py`, `src/detect.py`, `src/app_demo.py` 三大核心工具。
