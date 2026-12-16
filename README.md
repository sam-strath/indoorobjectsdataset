# Indoor Object Detection — TUT Indoor Dataset (`arXiv:1807.03142`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sam-strath/indoorobjectsdataset/blob/main/notebooks/indoor_object_detection_training.ipynb)

End-to-end Exploratory Data Analysis (EDA), verified **80 / 10 / 10% multi-label stratified dataset pipeline**, and **high-mAP object detection training & evaluation notebook** (`YOLO11-L` @ native `1280px` + Test-Time Augmentation + optional `RT-DETR-L` Weighted Boxes Fusion ensemble) for the **TUT Indoor Object Detection Dataset** introduced by Adhikari et al. ([arXiv:1807.03142](https://arxiv.org/pdf/1807.03142), IEEE EUVIP 2018).

---

## Repository Structure

```text
indoorobjectsdataset/
├── README.md                                        # Quickstart, benchmark comparison & real-world robustness guide
├── requirements.txt                                 # GPU server / Colab Python dependencies
├── .gitignore                                       # Excludes raw 400MB zip/images, checkpoints & *:Zone.Identifier
├── src/
│   ├── __init__.py
│   ├── dataset_utils.py                             # Dlib XML parser, OOB clipping, 80/10/10 splitter, YOLO & COCO exporters
│   └── eda_analysis.py                              # Reproducible local EDA script generating stats + 7 diagnostic figures
├── eda/
│   ├── EDA_REPORT.md                                # Full local Exploratory Data Analysis report
│   ├── eda_summary.json                             # Machine-readable dataset, photometric & split statistics
│   └── figures/                                     # 7 publication-grade EDA diagnostic visualizations
├── notebooks/
│   └── indoor_object_detection_training.ipynb       # Complete training, 7-class mAP evaluation & Good/Bad gallery notebook
└── tests/
    └── test_dataset_utils.py                        # Unit tests for XML parsing, box clipping, 80/10/10 splits & exports
```

---

## Quickstart: Running on Your Remote GPU Jupyter Server (and Sharing via Colab)

### 1. Push / Clone Repository & Transfer the Local Dataset Archive
Because raw images (`~400 MB`) are excluded via `.gitignore` to keep the Git repository fast and portable, copy `Indoor Object Detection Dataset.zip` once to your remote server root (the pipeline auto-extracts it on first run):

```bash
# On your remote GPU server:
git clone git@github.com:sam-strath/indoorobjectsdataset.git
cd indoorobjectsdataset
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# From your local machine (copy the local zip into the remote repo root):
scp "Indoor Object Detection Dataset.zip" <user>@<remote-host>:/path/to/indoorobjectsdataset/
```

*(Alternatively, if the images are already stored elsewhere on the remote server, set `export INDOOR_DATASET_DIR=/path/to/Indoor\ Object\ Detection\ Dataset`.)*

### 2. Run Unit Tests & Re-verify Local EDA (Optional)
```bash
python -m unittest discover -s tests -v
python src/eda_analysis.py
```

### 3. Train & Evaluate in Jupyter (`notebooks/indoor_object_detection_training.ipynb`)
Open `notebooks/indoor_object_detection_training.ipynb` on your remote Jupyter server and **Run All Cells**:
- Auto-detects GPU VRAM (`A100/H100/L40S` -> `batch=16` @ `1280px`; `RTX 3090/4090` -> `batch=8` @ `1280px`; `T4/V100` -> `batch=4` @ `1280px`).
- Builds the exact **80% Train (`1,771`) / 10% Val (`221`) / 10% Test (`221`)** split with **all 7 classes** verified in every split.
- Fine-tunes `YOLO11-L` at native `1280px` resolution with LVIS Repeat-Factor Oversampling and `close_mosaic=15`.
- Evaluates **per-class and overall `mAP@0.5` & `mAP@0.5:0.95`** across all 7 classes with TTA + NMS calibration, benchmarks against published literature, and saves **Good vs. Bad Validation Set prediction galleries**.
- **Colab Link Tip:** Once executed on your remote server, all tables and figures remain embedded in `notebooks/indoor_object_detection_training.ipynb`. Upload the executed `.ipynb` to [Google Colab](https://colab.research.google.com/) (or open from GitHub in Colab) and click **Share -> Anyone with the link** to share your results link without re-training on slower Colab hardware.

---

## Key Local EDA Highlights (Full Report in [`eda/EDA_REPORT.md`](eda/EDA_REPORT.md))

| Metric / Dimension | Finding on Local Dataset | Direct Modeling Action |
| :--- | :--- | :--- |
| **Scale & Resolution** | **2,213 RGB frames**, **100% uniform `1280 × 720`**, **4,595 boxes** across 7 classes (+6 empty frames). | Train & validate at **native `imgsz=1280`** (`rect=True` in val) so medium `exit`/`clock`/`fireextinguisher` boxes aren't shrunk 4× in area. |
| **20.8× Class Imbalance** | `fireextinguisher` (**1,684**) & `chair` (**1,662**) = 72.8% of boxes; `screen` (**115**) & `printer` (**81**) = 4.3%. | **LVIS Repeat-Factor Oversampling** (`printer` 3×, `screen`/`trashbin`/`clock` 2×) compresses training imbalance to **7.3×**. |
| **11 Out-of-Bounds XML Boxes** | 11 boxes exceed `[0, 1280] × [0, 720]` (up to `y2=725`, `x1=-2`), including **2 of 81 rare `printer` boxes**. | Deterministic coordinate clipping in `parse_tut_dataset` rescues all 11 boxes from being dropped by YOLO label validation. |
| **Sequence Skew & Missing Classes** | `sequence_3` holds **52.15%** of frames; `printer` has **0 boxes** in `seq_1, seq_4, seq_5`. | Whole-sequence holdout leaves 0 `printer`s in val/test; we use **Iterative Multi-Label Stratification** (plus a `temporal_block` option). |
| **Temporal Video Leakage** | Adjacent frames ($\Delta t = 1$) have median pixel correlation **$r = 0.711$** (`94.1%` neighbor overlap in random splits). | Explains >96–99% public mAP@0.5 scores; we provide `SPLIT_STRATEGY = "temporal_block"` (`18.7%` boundary overlap) for robustness testing. |
| **Visual Domain Audit** | 1) `fireextinguisher` merges **3D red canisters** + **2D wall signs**; 2) Empty frame `frame_s2_18.jpg` contains unannotated distant `exit` & `trashbin`. | Crucial context for failure analysis ("false positives" on true unlabeled objects) and real-world ontology design. |

---

## Published Benchmarks on the TUT Indoor Dataset

| Study | Model Architecture | Evaluation Split & Metric Protocol | `mAP@0.5` (%) | `mAP@0.5:0.95` (%) | Speed (FPS) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Asim et al. (2026, *CMC*)** | Fine-Tuned **YOLOv9s** + Albumentations | RGB TUT Indoor split | **99.10%** | **88.70%** | — |
| **Adhikari et al. (2018, *EUVIP*)** | TensorFlow **SSD MobileNet** | 80/20 sequential per-video (`IoU ≥ 0.5`) | **97.73%** | — | **27.41** |
| **Adhikari et al. (2018, *EUVIP*)** | **RetinaNet** (ResNet-50) | 80/20 sequential per-video (`IoU ≥ 0.5`) | **96.60%** | — | 13.00 |
| **Adhikari et al. (2018, *EUVIP*)** | TensorFlow **Faster R-CNN** (ResNet-50) | 80/20 sequential per-video (`IoU ≥ 0.5`) | **96.54%** | — | 11.80 |
| **Adhikari et al. (2018, *EUVIP*)** | **RetinaNet** (ResNet-101) | 80/20 sequential per-video (`IoU ≥ 0.5`) | **95.93%** | — | 9.64 |
| **Adhikari et al. (2018, *EUVIP*)** | **RetinaNet** (VGG-16) | 80/20 sequential per-video (`IoU ≥ 0.5`) | **95.67%** | — | 9.79 |
| **Adhikari et al. (2018, *EUVIP*)** | TensorFlow **Faster R-CNN** (ResNet-101) | 80/20 sequential per-video (`IoU ≥ 0.5`) | **95.06%** | — | 9.69 |
| **Adhikari et al. (2018, *EUVIP*)** | **RetinaNet** (VGG-19) | 80/20 sequential per-video (`IoU ≥ 0.5`) | **94.57%** | — | 8.66 |

---

## Summary: Making the Detector Robust for the Real World

1. **Cross-Building Generalization & Group Splits:** Collect multi-building data (offices, hospitals, retail, warehouses, international ISO/NFPA exit signs) and split strictly by **building/floor** rather than video frame to eliminate temporal correlation ($r = 0.711$).
2. **Split `fireextinguisher` into `canister` vs. `wall_sign`:** Prevents dangerous false safety compliance when a wall placard remains mounted above an empty/missing extinguisher bracket.
3. **Out-of-Fold Label-Noise Healing:** Run 5-fold confident learning to surface and annotate missed distant objects left behind by the dataset's original two-stage semi-automatic annotation pipeline.
4. **Open-Set Hard Negatives:** Add 10–15% negative indoor scenes containing visually confusable distractors (red jackets/hydrants, framed posters, glass reflections, green directional signs).
5. **Low-Lux, Motion-Blur & Video-Tracking Hardening:** Augment with directional camera-pan PSF blur and emergency low-light noise; pair frame-level detections with **ByteTrack** temporal smoothing and **SAHI** tiled inference for wide-angle 4K CCTV feeds.
