#!/usr/bin/env python3
"""
腳本: src/build_v2_dataset.py
=============================================================================
功能:
建立第二版「先分割 ➔ 後增強 (Split-Before-Augment)」無資料洩漏標準資料集：
1. 來源：唯讀整合專案內 822 張去重純原圖：
   - archive/02_curation_pool_767 (767 張通用母體原圖)
   - experiments/v1_aug_before_split/dataset/raw_overhead_57 (扣除 .rf. 重複後 55 張台灣俯視原圖)
2. 連拍相似防洩漏分組：計算感知雜湊 (dHash <= 5)，將相鄰連拍幀鎖定在同一群組，
   絕不拆散到 Train 與 Valid/Test。
3. 嚴格分層分割 (70% Train / 20% Valid / 10% Test)：
   - 依 (來源池, 類別組合) 分層抽樣，確保 Valid 與 Test 100% 為未經增強的真實原圖。
4. 只對 Train 進行 3 倍擬真資料增強 (Augment-Train-Only)：
   - 每張訓練原圖輸出：1 張原圖 + 2 張 CCTV 擬真增強圖（水平翻轉＋光影/壓縮噪點、
     微幅旋轉反射補邊＋動態模糊/亮度微調），並精準同步轉換 YOLO 標註框。
5. 輸出至 experiments/v2_split_before_aug/dataset/，並產生 data.yaml 與 split_manifest.json。
=============================================================================
"""

import io
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POOL_767_DIR = PROJECT_ROOT / "archive" / "02_curation_pool_767"
RAW_57_DIR = PROJECT_ROOT / "experiments" / "v1_aug_before_split" / "dataset" / "raw_overhead_57"
TARGET_DIR = PROJECT_ROOT / "experiments" / "v2_split_before_aug" / "dataset"

SEED = 42
TRAIN_RATIO = 0.70
VALID_RATIO = 0.20
TEST_RATIO = 0.10


def compute_dhash(img_path: Path, hash_size: int = 8) -> int:
    img = cv2.imread(str(img_path))
    if img is None:
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size))
    diff = resized[:, 1:] > resized[:, :-1]
    return int(sum(2**i for i, v in enumerate(diff.flatten()) if v))


def hamming(h1: int, h2: int) -> int:
    return bin(h1 ^ h2).count("1")


def read_yolo_boxes(lbl_path: Path):
    """讀取 YOLO 標註檔，同時相容標準 5 欄矩形框 (cls cx cy w h) 與 >5 欄多邊形分割座標 (cls x1 y1 x2 y2 ...)"""
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        coords = list(map(float, parts[1:]))
        if len(coords) == 4:
            cx, cy, bw, bh = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            # 多邊形分割座標 -> 精準轉換為軸對齊外接矩形框
            xs = coords[0::2]
            ys = coords[1::2]
            x_min = max(0.0, min(1.0, min(xs)))
            x_max = max(0.0, min(1.0, max(xs)))
            y_min = max(0.0, min(1.0, min(ys)))
            y_max = max(0.0, min(1.0, max(ys)))
            cx = (x_min + x_max) / 2.0
            cy = (y_min + y_max) / 2.0
            bw = x_max - x_min
            bh = y_max - y_min
        else:
            continue
        # 嚴格裁切確保所有座標落在合法範圍 [0, 1]
        x1 = max(0.0, min(1.0, cx - bw / 2.0))
        y1 = max(0.0, min(1.0, cy - bh / 2.0))
        x2 = max(0.0, min(1.0, cx + bw / 2.0))
        y2 = max(0.0, min(1.0, cy + bh / 2.0))
        nbw, nbh = x2 - x1, y2 - y1
        if nbw > 0.002 and nbh > 0.002:
            boxes.append((cls_id, (x1 + x2) / 2.0, (y1 + y2) / 2.0, nbw, nbh))
    return boxes


def write_yolo_boxes(lbl_path: Path, boxes):
    lines = [
        f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"
        for cls_id, cx, cy, bw, bh in boxes
    ]
    lbl_path.write_text("".join(lines), encoding="utf-8")


def collect_base_originals():
    """收集 822 張去重純原圖"""
    records = []

    # 1. Pool 767
    p767_imgs = sorted((POOL_767_DIR / "images").glob("*.*"))
    for img_p in p767_imgs:
        if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        lbl_p = POOL_767_DIR / "labels" / f"{img_p.stem}.txt"
        boxes = read_yolo_boxes(lbl_p)
        clses = {b[0] for b in boxes}
        cls_profile = "covered" if clses == {0} else ("uncovered" if clses == {1} else "both")
        records.append({
            "uid": f"pool767__{img_p.stem}",
            "source": "pool_767",
            "base_key": img_p.stem,
            "img_path": img_p,
            "lbl_path": lbl_p,
            "boxes": boxes,
            "cls_profile": cls_profile,
            "dhash": compute_dhash(img_p),
        })

    # 2. Raw Overhead 57 -> 去重 .rf. 後 55 張
    seen_r57 = set()
    for img_p in sorted(RAW_57_DIR.glob("*.*")):
        if img_p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        base_key = img_p.name.split(".rf.")[0]
        if base_key in seen_r57:
            continue
        seen_r57.add(base_key)
        lbl_p = img_p.with_suffix(".txt")
        boxes = read_yolo_boxes(lbl_p)
        clses = {b[0] for b in boxes}
        cls_profile = "covered" if clses == {0} else ("uncovered" if clses == {1} else "both")
        records.append({
            "uid": f"overhead__{base_key}",
            "source": "raw_overhead_55",
            "base_key": base_key,
            "img_path": img_p,
            "lbl_path": lbl_p,
            "boxes": boxes,
            "cls_profile": cls_profile,
            "dhash": compute_dhash(img_p),
        })

    return records


def group_near_duplicates(records, threshold: int = 5):
    """使用 Union-Find 將同來源中 dHash <= threshold 的連拍相鄰幀綁成原子群組"""
    by_src = defaultdict(list)
    for r in records:
        by_src[r["source"]].append(r)

    groups = []
    for src, recs in by_src.items():
        n = len(recs)
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n):
            hi = recs[i]["dhash"]
            for j in range(i + 1, n):
                if hamming(hi, recs[j]["dhash"]) <= threshold:
                    union(i, j)

        comp = defaultdict(list)
        for i in range(n):
            comp[find(i)].append(recs[i])

        for members in comp.values():
            # 代表該群組的分層鍵：(source, 多數類別)
            cls_counts = Counter(m["cls_profile"] for m in members)
            dominant_cls = cls_counts.most_common(1)[0][0]
            groups.append({
                "stratum": f"{src}__{dominant_cls}",
                "members": members,
            })

    return groups


def stratified_group_split(groups):
    """按分層嚴格執行 70% Train / 20% Valid / 10% Test 群組分割"""
    rng = random.Random(SEED)
    by_stratum = defaultdict(list)
    for g in groups:
        by_stratum[g["stratum"]].append(g)

    splits = {"train": [], "valid": [], "test": []}

    for stratum, glist in sorted(by_stratum.items()):
        rng.shuffle(glist)
        total_imgs = sum(len(g["members"]) for g in glist)
        target_val = max(1, round(total_imgs * VALID_RATIO)) if len(glist) >= 3 else 0
        target_test = max(1, round(total_imgs * TEST_RATIO)) if len(glist) >= 3 else 0

        # 優先填滿 test 與 valid（避免小樣本類別如 overhead_covered=5 張在 valid/test 為 0）
        val_count = 0
        test_count = 0
        for idx, g in enumerate(glist):
            g_size = len(g["members"])
            remaining_groups = len(glist) - idx - 1
            if test_count < target_test and remaining_groups >= 2:
                splits["test"].extend(g["members"])
                test_count += g_size
            elif val_count < target_val and remaining_groups >= 1:
                splits["valid"].extend(g["members"])
                val_count += g_size
            else:
                splits["train"].extend(g["members"])

    return splits


def aug_variant_1_flip_lighting(img: np.ndarray, boxes, rng: random.Random):
    """增強變體 1：水平翻轉 + 日夜亮度/對比微調 + 隨機陰影/輕微壓縮噪點"""
    out = cv2.flip(img, 1)
    new_boxes = [(c, max(0.0, min(1.0, 1.0 - cx)), cy, bw, bh) for c, cx, cy, bw, bh in boxes]

    # 亮度與對比調整（模擬晴天反光 / 陰天昏暗）
    alpha = rng.uniform(0.82, 1.22)
    beta = rng.uniform(-18, 18)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)

    # 35% 機率疊加局部斜向陰影（模擬天橋或建築陰影）
    if rng.random() < 0.35:
        h, w = out.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, x2 = rng.randint(0, w), rng.randint(0, w)
        poly = np.array([[x1, 0], [w, 0], [w, h], [x2, h]], dtype=np.int32)
        cv2.fillPoly(mask, [poly], 255)
        shadow_factor = rng.uniform(0.68, 0.85)
        shadowed = (out.astype(np.float32) * shadow_factor).astype(np.uint8)
        out = np.where(mask[:, :, None] == 255, shadowed, out)

    # 模擬監視器 RTSP 壓縮微粒感
    q = rng.randint(60, 88)
    ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if ok:
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return out, new_boxes


def aug_variant_2_rotate_blur(img: np.ndarray, boxes, rng: random.Random):
    """增強變體 2：微幅旋轉 (±3°~±9°, 反射補邊無黑框) + 輕微動態模糊或色彩微調"""
    h, w = img.shape[:2]
    angle = rng.choice([-1, 1]) * rng.uniform(3.0, 9.0)
    scale = rng.uniform(0.95, 1.05)
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    new_boxes = []
    for cls_id, cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        orig_area = max(1.0, (x2 - x1) * (y2 - y1))

        corners = np.array([
            [x1, y1, 1.0],
            [x2, y1, 1.0],
            [x2, y2, 1.0],
            [x1, y2, 1.0],
        ])
        trans = corners @ M.T
        nx1 = max(0.0, min(w - 1.0, float(trans[:, 0].min())))
        ny1 = max(0.0, min(h - 1.0, float(trans[:, 1].min())))
        nx2 = max(0.0, min(w - 1.0, float(trans[:, 0].max())))
        ny2 = max(0.0, min(h - 1.0, float(trans[:, 1].max())))

        nw = nx2 - nx1
        nh = ny2 - ny1
        if nw >= 4.0 and nh >= 4.0 and (nw * nh) >= 0.25 * orig_area:
            ncx = ((nx1 + nx2) / 2.0) / w
            ncy = ((ny1 + ny2) / 2.0) / h
            nbw = nw / w
            nbh = nh / h
            new_boxes.append((cls_id, ncx, ncy, nbw, nbh))

    # 50% 機率施加輕微動態模糊（模擬高速行駛車輛）
    if rng.random() < 0.50:
        k = rng.choice([3, 5])
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k  # 水平動態模糊
        else:
            kernel[:, k // 2] = 1.0 / k  # 垂直動態模糊
        out = cv2.filter2D(out, -1, kernel)
    else:
        # 輕微飽和度與亮度變化（模擬陰雨／霧霾）
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * rng.uniform(0.80, 1.20), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * rng.uniform(0.85, 1.15), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return out, new_boxes


def main():
    print("=" * 72)
    print(" [V2 BUILD] 建立第二版「先分割 ➔ 後增強」無資料洩漏標準資料集")
    print("=" * 72)

    records = collect_base_originals()
    print(f" 1. 讀取去重純原圖總數: {len(records)} 張")
    print(f"    來源構成: {dict(Counter(r['source'] for r in records))}")

    groups = group_near_duplicates(records, threshold=5)
    multi_groups = [g for g in groups if len(g["members"]) > 1]
    print(f" 2. 連拍相似防洩漏分組: 共 {len(groups)} 個原子群組 (其中 {len(multi_groups)} 組含相鄰相似幀，已鎖定同組)")

    splits = stratified_group_split(groups)

    # 確認零資料洩漏
    uid_sets = {k: {r["uid"] for r in v} for k, v in splits.items()}
    assert not (uid_sets["train"] & uid_sets["valid"]), "Leakage detected between train and valid!"
    assert not (uid_sets["train"] & uid_sets["test"]), "Leakage detected between train and test!"
    assert not (uid_sets["valid"] & uid_sets["test"]), "Leakage detected between valid and test!"
    print(" 3. 分割零洩漏檢查: PASSED (Train / Valid / Test 交集為 0)")

    # 清空並重建目標資料夾
    for sp in ["train", "valid", "test"]:
        img_d = TARGET_DIR / sp / "images"
        lbl_d = TARGET_DIR / sp / "labels"
        if img_d.exists():
            shutil.rmtree(img_d)
        if lbl_d.exists():
            shutil.rmtree(lbl_d)
        img_d.mkdir(parents=True, exist_ok=True)
        lbl_d.mkdir(parents=True, exist_ok=True)

    # 寫入 Valid 與 Test (100% 純原圖，絕不增強)
    for sp in ["valid", "test"]:
        for r in tqdm(splits[sp], desc=f"寫入純原圖 ({sp})"):
            dst_img = TARGET_DIR / sp / "images" / f"{r['uid']}.jpg"
            dst_lbl = TARGET_DIR / sp / "labels" / f"{r['uid']}.txt"
            shutil.copy2(r["img_path"], dst_img)
            write_yolo_boxes(dst_lbl, r["boxes"])

    # 寫入 Train (1 原圖 + 2 增強變體 = 3x)
    rng = random.Random(SEED)
    train_total_written = 0
    for r in tqdm(splits["train"], desc="寫入並增強訓練集 (train 3x)"):
        img = cv2.imread(str(r["img_path"]))
        if img is None:
            continue

        # (a) 原始圖
        shutil.copy2(r["img_path"], TARGET_DIR / "train" / "images" / f"{r['uid']}__orig.jpg")
        write_yolo_boxes(TARGET_DIR / "train" / "labels" / f"{r['uid']}__orig.txt", r["boxes"])
        train_total_written += 1

        # (b) 增強變體 1: 水平翻轉 + 光影/陰影 + 壓縮噪點
        img1, boxes1 = aug_variant_1_flip_lighting(img, r["boxes"], rng)
        cv2.imwrite(str(TARGET_DIR / "train" / "images" / f"{r['uid']}__aug1_flip_light.jpg"), img1)
        write_yolo_boxes(TARGET_DIR / "train" / "labels" / f"{r['uid']}__aug1_flip_light.txt", boxes1)
        train_total_written += 1

        # (c) 增強變體 2: 微幅旋轉(反射補邊) + 動態模糊/色彩微調
        img2, boxes2 = aug_variant_2_rotate_blur(img, r["boxes"], rng)
        if boxes2:
            cv2.imwrite(str(TARGET_DIR / "train" / "images" / f"{r['uid']}__aug2_rot_blur.jpg"), img2)
            write_yolo_boxes(TARGET_DIR / "train" / "labels" / f"{r['uid']}__aug2_rot_blur.txt", boxes2)
            train_total_written += 1

    # 產出 data.yaml
    yaml_content = f"""path: {TARGET_DIR.as_posix()}
train: train/images
val: valid/images
test: test/images

nc: 2
names: ['covered', 'uncovered']
"""
    (TARGET_DIR / "data.yaml").write_text(yaml_content, encoding="utf-8")

    # 產出可追溯分割清單 split_manifest.json
    manifest = {
        "strategy": "split_before_augment_v2",
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "valid": VALID_RATIO, "test": TEST_RATIO},
        "train_augmentation_multiplier": 3,
        "summary": {
            "total_unique_originals": len(records),
            "train_originals": len(splits["train"]),
            "train_after_3x_aug": train_total_written,
            "valid_pure_originals": len(splits["valid"]),
            "test_pure_originals": len(splits["test"]),
            "total_dataset_images": train_total_written + len(splits["valid"]) + len(splits["test"]),
            "breakdown_by_split": {
                sp: {
                    "sources": dict(Counter(r["source"] for r in splits[sp])),
                    "classes": dict(Counter(r["cls_profile"] for r in splits[sp])),
                }
                for sp in ["train", "valid", "test"]
            },
        },
        "splits": {
            sp: [r["uid"] for r in splits[sp]] for sp in ["train", "valid", "test"]
        },
    }
    (TARGET_DIR / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 72)
    print(" [SUCCESS] V2「先分割 ➔ 後增強」資料集建構完成！")
    print(f" - 輸出路徑        : {TARGET_DIR}")
    print(f" - Train (訓練集)  : {len(splits['train'])} 張原圖 ➔ 3x 增強後共 {train_total_written} 張")
    print(f" - Valid (驗證集)  : {len(splits['valid'])} 張 (100% 純原圖，無增強)")
    print(f" - Test  (測試集)  : {len(splits['test'])} 張 (100% 純原圖，無增強)")
    print(f" - 各集合來源分佈  :")
    for sp in ["train", "valid", "test"]:
        bd = manifest["summary"]["breakdown_by_split"][sp]
        print(f"     {sp:5s}: sources={bd['sources']}, classes={bd['classes']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
