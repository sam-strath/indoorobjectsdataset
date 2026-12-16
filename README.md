# Indoor Object Detection — TUT Indoor Dataset (`arXiv:1807.03142`)

[![Open Streamlined Colab Notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sam-strath/indoorobjectsdataset/blob/main/notebooks/indoor_object_detection_colab.ipynb)

- **Streamlined Standalone Google Colab Notebook (Auto-Downloads from Zenodo `2654485`, `compact_640` only):** [`notebooks/indoor_object_detection_colab.ipynb`](notebooks/indoor_object_detection_colab.ipynb)
- **Full Remote GPU Server Notebook (with checkpoint resume & multi-run tools):** [`notebooks/indoor_object_detection_training.ipynb`](notebooks/indoor_object_detection_training.ipynb)

End-to-end Exploratory Data Analysis (EDA), verified **80 / 10 / 10% multi-label stratified dataset pipeline** with **pre-downscaled `640 × 360` image export**, and **fast, high-mAP compact object detection notebook** (`YOLO11-S` / `YOLO11-N` @ `640px` + RAM caching + Test-Time Augmentation) for the **TUT Indoor Object Detection Dataset** introduced by Adhikari et al. ([arXiv:1807.03142](https://arxiv.org/pdf/1807.03142), IEEE EUVIP 2018).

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
├── app/                                             # Real-time bounding-box web app + collaborative labelling studio
│   ├── server.py                                    # FastAPI + WebSocket (/ws/detect) backend with token auth
│   ├── detector.py                                  # Hot-swappable YOLO engine (rectilinear + 360° multi-tile modes)
│   ├── storage.py                                   # SQLite (WAL) store for dynamic categories, boxes & YOLO/COCO exports
│   └── static/                                      # Responsive dark-mode HTML5 Canvas UI (desktop & mobile camera ready)
├── scripts/
│   └── run_app.sh                                   # 1-command launcher (local, quick tunnel, or custom Cloudflare domain)
├── deploy/
│   ├── CLOUDFLARE_SETUP.md                          # Step-by-step custom Cloudflare domain & Zero Trust setup guide
│   └── cloudflare_tunnel_config.example.yml         # Example named tunnel ingress config
└── tests/
    ├── test_dataset_utils.py                        # Unit tests for XML parsing, box clipping, 80/10/10 splits & exports
    └── test_web_app.py                              # Integration tests for WebSocket detection, categories, labelling & auth
```

---

## Real-Time Detection & Collaborative Labelling Web App (Local + Cloudflare Domain)

Launch the integrated **Real-Time Detector + Collaborative Labelling Studio** locally or expose it through your Cloudflare domain (full guide in [`deploy/CLOUDFLARE_SETUP.md`](deploy/CLOUDFLARE_SETUP.md)):

```bash
# 1. Run locally at http://localhost:8000
./scripts/run_app.sh

# 2. Share via your custom Cloudflare domain (with built-in workspace token gate)
APP_ACCESS_TOKEN="team-passcode" CLOUDFLARE_TUNNEL_TOKEN="<TOKEN>" ./scripts/run_app.sh --token-tunnel

# 3. Or launch an instant temporary https://*.trycloudflare.com link
APP_ACCESS_TOKEN="team-passcode" ./scripts/run_app.sh --quick-tunnel
```

**Key App Capabilities:**
- **Live Real-Time Bounding Boxes (`/ws/detect`):** Stream a laptop webcam, a **smartphone rear camera remotely over Cloudflare HTTPS** (handheld Matterport-style preview), an uploaded walkthrough video / **360° equirectangular panorama** (with automatic `360° Multi-Tile` mode), or live corridor sequences from the local TUT Indoor dataset.
- **1-Click Semi-Automatic Capture & Stage-2 Proposals:** Freeze any live frame + its AI boxes directly into the Labelling Studio, or click **✨ AI Auto-Propose** on uploaded frames (implementing Adhikari et al.'s model-assisted annotation workflow).
- **Dynamic Custom Categories & Exports:** Add new categories + custom colors on the fly (e.g., `fireextinguisher_sign`, `door`, `smoke_detector`), draw/move/8-handle-resize boxes with hotkeys (`W`, `V`, `1–9`, `Ctrl+Z`, `Enter`), and export ready-to-train **Ultralytics YOLO (`.zip`)** or **COCO (`.json`)** datasets.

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

### 3. Train, Resume, or Evaluate in Jupyter (`notebooks/indoor_object_detection_training.ipynb`)
Open `notebooks/indoor_object_detection_training.ipynb` on your remote Jupyter server and choose `TRAINING_MODE` in **Section 2**:
- **`TRAINING_MODE = "compact_640"` *(Default — Recommended for 11 GB GPUs)***:
  - Pre-downscales all 2,213 images once from `1280 × 720` -> **`640 × 360`** (`yolo_dataset_640/`, 91 MB total cached in RAM via `cache="ram"`), keeping any existing `yolo_dataset/` and `yolo11l` checkpoints untouched.
  - Fine-tunes COCO-pretrained **`YOLO11-S` (`yolo11s.pt`, 9.4M params, `batch=16` on 11 GB VRAM)** for **35 epochs** (`close_mosaic=10`), converging in ~3–5 minutes.
- **`TRAINING_MODE = "resume_large"` *(Pick Up Interrupted `yolo11l` Run)***:
  - Auto-discovers your interrupted `runs/indoor_detection/yolo11l_*/weights/last.pt` checkpoint, restores exact epoch/optimizer state, and optionally caps total epochs via `RESUME_TARGET_TOTAL_EPOCHS = 40` (saving a `last_original_backup.pt` copy) so you don't have to wait for all 100 original epochs on an 11 GB GPU.
- **`TRAINING_MODE = "eval_existing"`**:
  - Skips training and immediately evaluates + generates Good/Bad validation galleries from an existing `best.pt` checkpoint (and automatically compares all completed runs side-by-side in Section 9).
- Evaluates **per-class and overall `mAP@0.5` & `mAP@0.5:0.95`** across all 7 classes with TTA + NMS calibration, benchmarks against published literature, and saves **Good vs. Bad Validation Set prediction galleries**.
- **Colab Link Tip:** Once executed on your remote server, all tables and figures remain embedded in `notebooks/indoor_object_detection_training.ipynb`. Upload the executed `.ipynb` to [Google Colab](https://colab.research.google.com/) (or open from GitHub in Colab) and click **Share -> Anyone with the link** to share your results link without re-training on slower Colab hardware.

---

## Key Local EDA Highlights (Full Report in [`eda/EDA_REPORT.md`](eda/EDA_REPORT.md))

| Metric / Dimension | Finding on Local Dataset | Direct Modeling Action |
| :--- | :--- | :--- |
| **Scale & Downscaling** | **2,213 RGB frames**, uniform `1280 × 720`, **4,595 boxes** (**99.8%** `≥ 32×32 px`, **100%** of rare `printer`/`screen` `> 340 px`). | Downscaling `0.5×` to **`640 × 360`** keeps 99.8% of objects `≥ 16×16 px` while cutting training/inference compute **16×** with compact `YOLO11-S`. |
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

## Summary: Real-World Robustness for a Matterport-Style Workflow (Handheld & 360° Cameras)

This detector is designed to feed into a **Matterport-style 3D digital-twin, spatial-capture, and automated asset-tagging ("Mattertag" / BIM inventory)** pipeline. Full engineering recommendations in Section 11 of [`notebooks/indoor_object_detection_training.ipynb`](notebooks/indoor_object_detection_training.ipynb) cover:

1. **360° Cameras (Equirectangular & Dual-Fisheye — Matterport Pro2/Pro3, Ricoh Theta, Insta360):**
   - Raw equirectangular panoramas severely warp ceiling/high-wall objects (`exit` signs $\bar{y}=0.317$, `clock`s $\bar{y}=0.371$) near the zenith pole, split objects across the $\pm 180^\circ$ wrap-around seam, and crush distant placards when downsampled from `5.7K–8K`.
   - **Solution:** Reproject each 360° station into **12–18 overlapping `640px` rectilinear gnomonic tangent-plane crops** ($90^\circ$ FoV across pitch rings $-25^\circ, 0^\circ, +30^\circ$), batch-infer all tiles in `< 25 ms` with compact **`YOLO11-S @ 640px`**, and deduplicate on the unit sphere via **Spherical NMS / 3D Ray-Cone WBF** (plus barrel/fisheye distortion training augmentations).
2. **Handheld Walkthrough Cameras (Smartphone / Handheld LiDAR Sweeps):**
   - Handheld room sweeps introduce rotational pan motion blur (mirrored in `sequence_1`/`sequence_4` Laplacian variance `< 100`), rolling-shutter skew, steep upward/downward camera pitch (`0.5×` ultra-wide lenses), and window backlighting (`sequence_2`).
   - **Solution:** Gate walkthrough video frames via **Laplacian sharpness + VIO/IMU angular velocity** so only crisp keyframes enter 3D projection, and widen pitch/roll (`degrees=15°`), perspective homography, and directional PSF blur augmentations during training.
3. **Multi-View 2D-to-3D Lifting & Spatial Deduplication:**
   - Because one physical object appears across 4–8 adjacent 360° stations or 20–60 handheld keyframes, refine 2D boxes with **SAM 2** foreground masks (preventing background wall depth bleed), ray-cast onto the 3D mesh/depth map via SfM/SLAM poses, and cluster in 3D space—suppressing single-view mirror/glass reflections while rescuing steep grazing-angle misses (e.g., foreshortened wall `screen`s).
4. **Digital-Twin Asset Compliance (`fireextinguisher` Sign vs. Canister):**
   - Split TUT Indoor's merged `fireextinguisher` class into `fireextinguisher_canister` and `fireextinguisher_sign` so automated facility/safety digital twins never tag a 2D wall placard above an empty bracket as a present extinguisher (and can auto-flag missing canisters in 3D).
5. **Cross-Property Generalization, Open-Set Clutter & Label-Noise Healing:**
   - Use **property-grouped splits** across residential/commercial/hospitality scans and international signage (`EXIT` text vs. ISO pictograms), add 10–15% hard-negative crops (mirrors, framed art, appliances), and heal missed semi-automatic labels via 5-fold confident learning + 3D multi-view consistency.
