# Exploratory Data Analysis (EDA): TUT Indoor Object Detection Dataset

**Dataset:** Indoor Object Detection Dataset (TUT Indoor, Version 1.1)  
**Reference Paper:** Bishwo Adhikari, Jukka Peltomäki, Jussi Puura, and Heikki Huttunen, *"Faster Bounding Box Annotation for Object Detection in Indoor Scenes"*, IEEE EUVIP 2018 ([arXiv:1807.03142](https://arxiv.org/pdf/1807.03142)).  
**Reproducible Script:** `python src/eda_analysis.py` (machine-readable output in `eda/eda_summary.json`).

---

## 1. Executive Summary & High-Impact Findings

1. **Exact Dataset Integrity:** All **2,213 RGB JPEG images** across the 6 video sequences (`sequence_1` to `sequence_6`) are intact on disk, with **100% uniform native resolution of `1280 × 720` (16:9 HD)** and **4,595 bounding box annotations** across **7 classes** — matching Section II of Adhikari et al. (2018) to the exact box.
2. **Severe 20.8× Class Imbalance:** The two dominant classes — `fireextinguisher` (1,684 boxes, 36.65%) and `chair` (1,662 boxes, 36.17%) — account for **72.8% of all annotations**, whereas `screen` (115 boxes, 2.50%) and `printer` (81 boxes, 1.76%) together make up only **4.26%**. Because 7-class mAP weights all classes equally ($\frac{1}{7}$ each), a single missed `printer` in a 10% validation split (~8 instances) costs ~1.8 percentage points of overall mAP!
3. **11 Out-of-Bounds Dlib XML Boxes Rescued:** Parsing raw `(left, top, width, height)` boxes uncovered **11 annotations extending outside `[0, 1280] × [0, 720]`** (e.g., `left = -2`, `top = -2`, `x2 = 1281`, `y2 = 725`), including **2 of the 81 rare `printer` instances** (`frame_s3_857.jpg`, `frame_s3_900.jpg`). Unclipped conversion produces out-of-range YOLO coordinates (`> 1.0` or `< 0.0`), causing Ultralytics to drop labels as corrupt. Deterministic coordinate clipping in `src/dataset_utils.py` rescues 100% of boxes.
4. **Why Whole-Sequence Splitting Violates All-Class Coverage:** `sequence_3` contains **52.15% of all frames (1,154/2,213)**, while `printer` is **completely absent (`0` instances)** from `sequence_1`, `sequence_4`, and `sequence_5` (and has only `1` box in `sequence_6`), and `screen` is absent from `sequence_1`. Holding out individual sequences makes 7-class validation/test mAP impossible.
5. **Temporal Video Correlation Explains 96–99% Public mAP Benchmarks:** Consecutive frames ($\Delta t = 1$) exhibit a median pixel Pearson correlation of **$r = 0.711$** (mean pixel difference `24.9 / 255`), compared to **$r = 0.015$** (mean difference `61.9 / 255`) for random frame pairs. Under standard frame-level 80/10/10 splitting, **94.12% of validation/test frames have an immediate temporal neighbor ($t \pm 1$) in the training set**. Grouping contiguous 8-frame blocks (`strategy="temporal_block"`) cuts adjacent-frame neighbor overlap nearly 5× down to **18.71%** while preserving all 7 classes in every split.
6. **Two Crucial Domain Discoveries from Visual Inspection:**
   - **Semantic Bimodality of `fireextinguisher`:** The `fireextinguisher` label annotates **both** 3D cylindrical red canisters *and* flat square red-and-white wall locator placards mounted above them (explaining its 2.06 boxes/image multiplicity and bimodal aspect ratio).
   - **Semi-Automatic Annotation Missed-Box Noise:** Among the **6 empty (`0`-box) frames**, visual inspection (e.g., `sequence_2/frame_s2_18.jpg`) reveals distant real ceiling `exit` signs and corridor `trashbin`s that fell below the Stage-1 Faster R-CNN proposal threshold during the paper's semi-automatic labeling campaign. High-resolution `1280px` modern detectors frequently detect these true objects, which appear superficially as "false positives" against incomplete ground truth.

---

## 2. Per-Class Quantitative Profile

![Class and Sequence Distribution](figures/01_class_and_sequence_distribution.png)

| Class ID | Class Name | Box Instances | Share (%) | Images Present | Image Prevalence (%) | Median `W × H` (px) | Median Area (% of Frame) | Median Aspect (`W/H`) | COCO Small (`<32²`) | COCO Medium (`32²–96²`) | COCO Large (`≥96²`) |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `fireextinguisher` | **1,684** | 36.65% | 818 | 36.96% | `87 × 112` | 1.08% | 0.81 | 6 (0.4%) | 763 (45.3%) | 915 (54.3%) |
| `1` | `chair` | **1,662** | 36.17% | 850 | 38.41% | `273 × 381` | 10.74% | 0.78 | 1 (0.1%) | 32 (1.9%) | 1,629 (98.0%) |
| `2` | `exit` | **545** | 11.86% | 504 | 22.77% | `108 × 79` | 0.95% | 1.34 | 4 (0.7%) | 278 (51.0%) | 263 (48.3%) |
| `3` | `clock` | **280** | 6.09% | 277 | 12.52% | `126 × 124` | 1.68% | 1.03 | 0 (0.0%) | 101 (36.1%) | 179 (63.9%) |
| `4` | `trashbin` | **228** | 4.96% | 170 | 7.68% | `188.5 × 349.5` | 7.05% | 0.54 | 0 (0.0%) | 21 (9.2%) | 207 (90.8%) |
| `5` | `screen` | **115** | 2.50% | 94 | 4.25% | `346 × 436` | 17.49% | 0.96 | 0 (0.0%) | 0 (0.0%) | 115 (100.0%) |
| `6` | `printer` | **81** | 1.76% | 81 | 3.66% | `386 × 556` | 23.98% | 0.68 | 0 (0.0%) | 0 (0.0%) | 81 (100.0%) |
| **Total** | **7 Classes** | **4,595** | **100.0%** | **2,207** (+6 empty) | — | — | — | — | **11 (0.2%)** | **1,195 (26.0%)** | **3,389 (73.8%)** |

---

## 3. Bounding Box Geometry, Aspect Ratios & Spatial Priors

![Bounding Box Scale and Aspect Ratio](figures/02_bbox_scale_and_aspect_ratio.png)

- **Why Native `imgsz=1280` Matters:** At `1280 × 720`, **51.0% of `exit` signs**, **45.3% of `fireextinguisher`s**, and **36.1% of `clock`s** fall in the COCO Medium regime (`32²` to `96²` px), with median box dimensions around `87–126 px`. Downsampling 2× to standard `imgsz=640` shrinks pixel area by **4×**, pushing hundreds of distant corridor `exit` signs and wall `fireextinguisher` placards into the `< 32 × 32 px` small-object regime where localization IoU (`mAP@0.5:0.95`) degrades sharply.
- **Distinctive Aspect-Ratio Signatures:**
  - `exit` signs are consistently horizontal ($\text{median } W/H = 1.34$).
  - `clock`s are tightly concentrated around square ($\text{median } W/H = 1.03$) because circular faces maintain a ~1:1 bounding box from frontal viewpoints.
  - `trashbin`s are tall vertical cylinders/bins ($\text{median } W/H = 0.54$).
  - `fireextinguisher` and `screen` are **strongly bimodal**: `fireextinguisher` splits between ~1:1 wall locator signs and ~1:2.2 canisters; `screen` splits between frontal 16:9 monitors and foreshortened side-angle corridor displays.
- **Low Intra-Image Box Overlap:** Across all 2,213 images, the **maximum ground-truth IoU between any two boxes is `0.3402`** (only 65 box pairs exceed `IoU ≥ 0.10`, and **zero** pairs exceed `IoU > 0.35`). Consequently, setting inference Non-Maximum Suppression (NMS) IoU around `0.55–0.60` cleanly eliminates duplicate predictions on the same object without risk of suppressing genuine adjacent objects.

![Spatial Center Heatmaps](figures/03_spatial_center_heatmaps.png)

- **Strong Vertical Gravity Priors:** `exit` ($\bar{y} = 0.317$), `clock` ($\bar{y} = 0.371$), and `fireextinguisher` ($\bar{y} = 0.394$) cluster in the upper third/half of the frame, whereas floor-standing `chair` ($\bar{y} = 0.513$), `trashbin` ($\bar{y} = 0.521$), and `printer` ($\bar{y} = 0.572$) occupy the mid-to-lower frame. **Training implication:** Vertical flipping (`flipud`) must remain `0.0` (disabled), while horizontal flipping (`fliplr=0.5`) and `mosaic=1.0` prevent overfitting to fixed hallway camera heights.

---

## 4. Scene Context, Co-Occurrence & Video Sequence Characteristics

![Co-occurrence and Scene Crowding](figures/04_cooccurrence_and_crowding.png)

| Sequence | Frames | Share (%) | Boxes | Empty Frames | Missing Frame IDs (v1.1 Cleanup) | Missing Classes | Mean Brightness (0–255) | Median Sharpness (Laplacian Var) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| `sequence_1` | 148 | 6.69% | 241 | 0 | `[140]` | `screen`, `printer` | 170.2 | 670.4 *(blurriest)* |
| `sequence_2` | 217 | 9.81% | 346 | 4 | None (`1..217`) | None (all 7) | 162.2 | 935.0 |
| `sequence_3` | 1,154 | 52.15% | 2,685 | 1 | None (`1..1154`) | None (all 7) | 165.3 | 1,036.8 *(sharpest)* |
| `sequence_4` | 278 | 12.56% | 438 | 1 | `[16, 266..283]` (19 frames) | `printer` | 162.9 | 950.3 |
| `sequence_5` | 229 | 10.35% | 466 | 0 | None (`1..229`) | `printer` | 170.3 | 909.3 |
| `sequence_6` | 187 | 8.45% | 419 | 0 | None (`1..187`) | None (`printer=1`) | 175.6 *(brightest)* | 751.6 |

- **Strong Shortcut Co-Occurrences:** **48.1% of `printer` images also contain a `trashbin`** and **24.7% contain a `clock`**, whereas `printer` never co-occurs (`0.0%`) with `fireextinguisher` or `screen`. Similarly, **46.8% of `exit` sign frames also contain a `fireextinguisher`**. Using `mosaic=1.0` + `mixup=0.15` during training breaks spurious room-background shortcuts by compositing objects from unrelated rooms.
- **Photometric & Motion-Blur Spread:** While average illumination is well-lit indoor office lighting (`162–176` luma, with dark backlit corridor outliers down to `83` in `sequence_2`), **camera-pan motion blur varies over two orders of magnitude** (Laplacian variance from `< 100` in blurred pans of `sequence_1` and `sequence_4` up to `> 2,500` in static shots).

![Photometrics and Temporal Correlation](figures/05_image_lighting_blur_and_temporal_leakage.png)

---

## 5. Data Quality Audit & Sample Visual Gallery

![Sample Annotated Frames and Edge Cases](figures/06_sample_annotated_grid_and_anomalies.png)

### Complete Audit of the 11 Out-of-Bounds XML Boxes (Auto-Clipped in Pipeline)

| Sequence | Filename | Class | Raw `[left, top, width, height]` | Raw `[x1, y1, x2, y2]` | Clipped `[x1, y1, x2, y2]` | Violation |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `sequence_1` | `frame_s1_6.jpg` | `fireextinguisher` | `[948, 499, 142, 226]` | `[948, 499, 1090, 725]` | `[948, 499, 1090, 720]` | `y2 = 725 > 720` |
| `sequence_2` | `frame_s2_43.jpg` | `chair` | `[-2, 168, 413, 532]` | `[-2, 168, 411, 700]` | `[0, 168, 411, 700]` | `x1 = -2 < 0` |
| `sequence_2` | `frame_s2_111.jpg` | `trashbin` | `[278, -2, 147, 424]` | `[278, -2, 425, 422]` | `[278, 0, 425, 422]` | `y1 = -2 < 0` |
| `sequence_3` | `frame_s3_857.jpg` | `printer` | `[541, 183, 639, 540]` | `[541, 183, 1180, 723]` | `[541, 183, 1180, 720]` | `y2 = 723 > 720` |
| `sequence_3` | `frame_s3_900.jpg` | `printer` | `[665, 520, 341, 201]` | `[665, 520, 1006, 721]` | `[665, 520, 1006, 720]` | `y2 = 721 > 720` |
| `sequence_3` | `frame_s3_903.jpg` | `trashbin` | `[467, -1, 176, 364]` | `[467, -1, 643, 363]` | `[467, 0, 643, 363]` | `y1 = -1 < 0` |
| `sequence_3` | `frame_s3_1099.jpg` | `chair` | `[249, 309, 500, 412]` | `[249, 309, 749, 721]` | `[249, 309, 749, 720]` | `y2 = 721 > 720` |
| `sequence_4` | `frame_s4_53.jpg` | `screen` | `[936, 431, 345, 263]` | `[936, 431, 1281, 694]` | `[936, 431, 1280, 694]` | `x2 = 1281 > 1280` |
| `sequence_5` | `frame_s5_49.jpg` | `trashbin` | `[838, 576, 86, 145]` | `[838, 576, 924, 721]` | `[838, 576, 924, 720]` | `y2 = 721 > 720` |
| `sequence_5` | `frame_s5_87.jpg` | `fireextinguisher` | `[651, 469, 157, 253]` | `[651, 469, 808, 722]` | `[651, 469, 808, 720]` | `y2 = 722 > 720` |
| `sequence_5` | `frame_s5_134.jpg` | `fireextinguisher` | `[460, 453, 148, 268]` | `[460, 453, 608, 721]` | `[460, 453, 608, 720]` | `y2 = 721 > 720` |

---

## 6. Verified 80/10/10 Train / Val / Test Split & Rare-Class Oversampling

![80/10/10 Split Verification](figures/07_split_verification_80_10_10.png)

Using iterative multi-label stratification (`create_splits(..., strategy="stratified", seed=42)`), all **2,213 images** partition cleanly into **1,771 Train (80.03%) / 221 Val (9.99%) / 221 Test (9.99%)**, balancing every single class and video sequence simultaneously:

| Class | Total Boxes | Train Boxes (80%) | Train Oversampled (`r_c`) | Val Boxes (10%) | Test Boxes (10%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fireextinguisher` | 1,684 | 1,345 (79.9%) | 1,428 (`1×`) | 167 (9.9%) | 172 (10.2%) |
| `chair` | 1,662 | 1,355 (81.5%) | 1,402 (`1×`) | 162 (9.7%) | 145 (8.7%) |
| `exit` | 545 | 434 (79.6%) | 536 (`1×`) | 56 (10.3%) | 55 (10.1%) |
| `clock` | 280 | 222 (79.3%) | 459 (`2×`) | 29 (10.4%) | 29 (10.4%) |
| `trashbin` | 228 | 179 (78.5%) | 403 (`2×`) | 25 (11.0%) | 24 (10.5%) |
| `screen` | 115 | 93 (80.9%) | 186 (`2×`) | 12 (10.4%) | 10 (8.7%) |
| `printer` | 81 | 65 (80.2%) | 195 (`3×`) | 8 (9.9%) | 8 (9.9%) |
| **Total** | **4,595** | **3,693** *(1,771 imgs)* | **4,609** *(2,271 entries)* | **459** *(221 imgs)* | **443** *(221 imgs)* |

---

## 7. Direct Modeling Decisions Driven by EDA

1. **High-Resolution `imgsz=1280` Training & Rectangular Inference (`rect=True`):** Preserves native `1280 × 720` fidelity without wasting FLOPs padding empty top/bottom squares during validation/testing.
2. **Repeat-Factor Oversampling (`dataset_oversampled.yaml`):** Compresses max class imbalance from **20.8× down to 7.3×** while keeping `val.txt` and `test.txt` 100% untouched.
3. **Mosaic (`1.0`) + MixUp (`0.15`) with `close_mosaic=15`:** Decouples rare classes (`printer`, `screen`) from fixed hallway backgrounds during early epochs, then calibrates bounding-box regression (`mAP@0.5:0.95`) on clean `1280 × 720` geometry in the final 15 epochs.
4. **Gravity-Respecting Augmentations (and Adaptation for Handheld / 360° Capture):** `flipud=0.0`, `fliplr=0.5`, `degrees=3.0` (widen to `12°–15°` + perspective/barrel distortion for tilted handheld walkthroughs), strong photometric jitter (`hsv_v=0.45`, `hsv_s=0.60`), plus motion-blur augmentation to handle `sequence_1`/`sequence_4` camera pans. For **Matterport-style 360° equirectangular panoramas**, reproject panoramas into overlapping rectilinear perspective tiles (cubemap / gnomonic tangent planes) prior to `1280px` inference so zenith-mounted `exit` signs ($\bar{y}=0.317$) and `clock`s ($\bar{y}=0.371$) avoid polar arc distortion.
5. **Dual Split Evaluation & Digital-Twin Ontology Notes:** Primary reporting on the standard 80/10/10 Multi-Label Stratified split (for direct apples-to-apples comparison against public benchmarks) alongside an optional 1-line switch (`SPLIT_STRATEGY = "temporal_block"`) to measure de-correlated temporal generalization. For downstream **Matterport / 3D digital-twin asset tagging**, split `fireextinguisher` into `canister` vs. `wall_sign` and fuse 2D detections across keyframes/stations in 3D space.
