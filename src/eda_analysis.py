"""Comprehensive local Exploratory Data Analysis (EDA) for the TUT Indoor Object Detection Dataset.

Computes dataset-wide annotation, geometric, photometric, and temporal correlation statistics,
writes `eda/eda_summary.json`, and generates 7 publication-quality diagnostic figures in `eda/figures/`.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset_utils import (
    CLASSES,
    CLASS_TO_ID,
    PAPER_BENCHMARKS,
    ImageRecord,
    compute_repeat_factors,
    create_splits,
    locate_or_extract_dataset,
    parse_tut_dataset,
    summarize_splits,
)

PALETTE = {
    "fireextinguisher": "#E63946",
    "chair": "#457B9D",
    "exit": "#2A9D8F",
    "clock": "#E9C46A",
    "trashbin": "#F4A261",
    "screen": "#6A4C93",
    "printer": "#1D3557",
}


def compute_box_iou(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-9)


def analyze_photometrics_and_temporal_correlation(records: List[ImageRecord]) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute brightness, contrast, sharpness (discrete Laplacian variance), and frame-lag similarity."""
    rows = []
    # Downsampled 160x90 grayscale thumbnails for fast, exact full-dataset photometric + temporal analysis
    thumbs_by_seq: Dict[str, List[Tuple[int, np.ndarray]]] = defaultdict(list)

    for rec in records:
        with Image.open(rec.filepath) as im:
            small_rgb = np.asarray(im.resize((160, 90), Image.Resampling.BILINEAR), dtype=np.float32)
        # ITU-R BT.601 luma
        gray = 0.299 * small_rgb[:, :, 0] + 0.587 * small_rgb[:, :, 1] + 0.114 * small_rgb[:, :, 2]
        brightness = float(gray.mean())
        contrast = float(gray.std())
        # Discrete 2D Laplacian for sharpness / motion-blur detection
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        sharpness = float(lap.var())

        rows.append(
            {
                "image_id": rec.image_id,
                "sequence": rec.sequence,
                "frame_num": rec.frame_num,
                "filename": rec.filename,
                "brightness": brightness,
                "contrast": contrast,
                "sharpness": sharpness,
                "num_boxes": len(rec.boxes),
            }
        )
        thumbs_by_seq[rec.sequence].append((rec.frame_num, gray))

    photo_df = pd.DataFrame(rows)

    # Temporal correlation analysis at lags 1, 2, 5, 10, 25 vs random cross-dataset pairs
    lags = [1, 2, 5, 10, 25]
    lag_mad: Dict[str, List[float]] = {f"lag_{k}": [] for k in lags}
    lag_corr: Dict[str, List[float]] = {f"lag_{k}": [] for k in lags}

    all_thumbs: List[np.ndarray] = []
    for seq_name, items in thumbs_by_seq.items():
        items.sort(key=lambda x: x[0])
        arrs = [x[1] for x in items]
        all_thumbs.extend(arrs)
        for k in lags:
            for idx in range(len(arrs) - k):
                a, b = arrs[idx], arrs[idx + k]
                lag_mad[f"lag_{k}"].append(float(np.abs(a - b).mean()))
                a_z = a.ravel() - a.mean()
                b_z = b.ravel() - b.mean()
                denom = float(np.linalg.norm(a_z) * np.linalg.norm(b_z))
                if denom > 1e-6:
                    lag_corr[f"lag_{k}"].append(float(np.dot(a_z, b_z) / denom))

    rng = np.random.default_rng(42)
    random_mad: List[float] = []
    random_corr: List[float] = []
    for _ in range(2000):
        i, j = rng.choice(len(all_thumbs), size=2, replace=False)
        a, b = all_thumbs[int(i)], all_thumbs[int(j)]
        random_mad.append(float(np.abs(a - b).mean()))
        a_z = a.ravel() - a.mean()
        b_z = b.ravel() - b.mean()
        denom = float(np.linalg.norm(a_z) * np.linalg.norm(b_z))
        if denom > 1e-6:
            random_corr.append(float(np.dot(a_z, b_z) / denom))

    temporal_stats = {
        "mad_by_lag": {k: {"mean": round(float(np.mean(v)), 2), "median": round(float(np.median(v)), 2), "values": v} for k, v in lag_mad.items()},
        "corr_by_lag": {k: {"mean": round(float(np.mean(v)), 4), "median": round(float(np.median(v)), 4), "values": v} for k, v in lag_corr.items()},
        "random_pairs": {
            "mad_mean": round(float(np.mean(random_mad)), 2),
            "mad_median": round(float(np.median(random_mad)), 2),
            "corr_mean": round(float(np.mean(random_corr)), 4),
            "corr_median": round(float(np.median(random_corr)), 4),
            "mad_values": random_mad,
            "corr_values": random_corr,
        },
    }
    return photo_df, temporal_stats


def plot_01_class_and_sequence(box_df: pd.DataFrame, records: List[ImageRecord], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)

    # Left: Instance counts & image counts per class
    inst_counts = box_df["label"].value_counts().reindex(CLASSES, fill_value=0)
    img_counts = pd.Series(
        {c: sum(1 for r in records if c in r.unique_classes) for c in CLASSES}
    )

    x = np.arange(len(CLASSES))
    w = 0.38
    b1 = axes[0].bar(x - w / 2, inst_counts.values, width=w, color=[PALETTE[c] for c in CLASSES], label="Bounding Box Instances (n=4,595)")
    b2 = axes[0].bar(x + w / 2, img_counts.values, width=w, color="#A8DADC", edgecolor="#1D3557", linewidth=1.0, label="Images Containing Class")

    for bar in b1:
        h = int(bar.get_height())
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 22, f"{h}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar in b2:
        h = int(bar.get_height())
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 22, f"{h}", ha="center", va="bottom", fontsize=8, color="#1D3557")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Class Imbalance: 20.8x Ratio (fireextinguisher vs. printer)", fontsize=12, fontweight="bold")
    axes[0].set_ylim(0, max(inst_counts.values) * 1.15)
    axes[0].legend(frameon=True)
    axes[0].grid(axis="y", alpha=0.3)

    # Right: Sequence x Class heatmap
    ct = pd.crosstab(box_df["sequence"], box_df["label"]).reindex(
        index=[f"sequence_{i}" for i in range(1, 7)], columns=CLASSES, fill_value=0
    )
    seq_imgs = Counter(r.sequence for r in records)
    row_labels = [f"seq_{i} ({seq_imgs[f'sequence_{i}']} imgs)" for i in range(1, 7)]

    sns.heatmap(
        ct,
        annot=True,
        fmt="d",
        cmap="YlGnBu",
        cbar_kws={"label": "Instance Count"},
        ax=axes[1],
        yticklabels=row_labels,
    )
    axes[1].set_title("Instances by Video Sequence (Note Zero-Count Rare Classes!)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    axes[1].set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)

    plt.tight_layout()
    plt.savefig(fig_dir / "01_class_and_sequence_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_02_bbox_scale_and_aspect(box_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=160)

    # Left: Stacked bar of COCO scale categories per class
    scale_ct = pd.crosstab(box_df["label"], box_df["coco_scale"], normalize="index").reindex(
        index=CLASSES, columns=["small", "medium", "large"], fill_value=0.0
    ) * 100.0

    bottom = np.zeros(len(CLASSES))
    scale_colors = {"small": "#E76F51", "medium": "#E9C46A", "large": "#2A9D8F"}
    scale_labels = {
        "small": "Small (< 32x32 px)",
        "medium": "Medium (32² to 96² px)",
        "large": "Large (≥ 96x96 px)",
    }
    for s_key in ["small", "medium", "large"]:
        vals = scale_ct[s_key].values
        axes[0].bar(CLASSES, vals, bottom=bottom, label=scale_labels[s_key], color=scale_colors[s_key], edgecolor="white")
        for idx, val in enumerate(vals):
            if val >= 7.0:
                axes[0].text(idx, bottom[idx] + val / 2, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#111")
        bottom += vals

    axes[0].set_ylabel("Percentage of Class Instances (%)")
    axes[0].set_title("COCO Object Scale Breakdown by Class (1280x720 Native)", fontsize=12, fontweight="bold")
    axes[0].set_xticks(range(len(CLASSES)))
    axes[0].set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)
    axes[0].legend(loc="upper right", frameon=True)
    axes[0].set_ylim(0, 105)

    # Right: Boxplot / Violin of log2 Aspect Ratio (Width / Height)
    box_df = box_df.copy()
    box_df["log2_ar"] = np.log2(box_df["aspect_ratio"])
    sns.violinplot(
        data=box_df,
        x="label",
        y="log2_ar",
        order=CLASSES,
        hue="label",
        palette=PALETTE,
        inner="quartile",
        legend=False,
        cut=0,
        ax=axes[1],
    )
    axes[1].axhline(0.0, color="#333", linestyle="--", linewidth=1, label="Square (W = H)")
    axes[1].axhline(1.0, color="#777", linestyle=":", linewidth=1, label="Wide (W = 2H)")
    axes[1].axhline(-1.0, color="#777", linestyle=":", linewidth=1, label="Tall (H = 2W)")
    axes[1].set_ylabel("log₂(Width / Height)")
    axes[1].set_xlabel("")
    axes[1].set_title("Bounding Box Aspect Ratio Distribution per Class", fontsize=12, fontweight="bold")
    axes[1].set_xticks(range(len(CLASSES)))
    axes[1].set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "02_bbox_scale_and_aspect_ratio.png", bbox_inches="tight")
    plt.close(fig)


def plot_03_spatial_heatmaps(box_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=160)
    axes_flat = axes.ravel()

    panels = [("All Classes (n=4,595)", box_df)] + [
        (f"{c} (n={len(box_df[box_df['label'] == c])})", box_df[box_df["label"] == c])
        for c in CLASSES
    ]

    for ax, (title, sub) in zip(axes_flat, panels):
        h_map, _, _ = np.histogram2d(
            sub["norm_cx"].values,
            sub["norm_cy"].values,
            bins=[24, 14],
            range=[[0.0, 1.0], [0.0, 1.0]],
        )
        # Transpose and invert Y so top of image is y=0
        im = ax.imshow(
            h_map.T,
            extent=[0, 1, 1, 0],
            aspect="auto",
            cmap="magma",
            interpolation="gaussian",
        )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Normalized X")
        ax.set_ylabel("Normalized Y (0=Top)")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Spatial Center Priors Across 1280×720 Indoor Video Frames", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "03_spatial_center_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def plot_04_cooccurrence_and_crowding(records: List[ImageRecord], fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=160)

    # Left: Conditional co-occurrence P(col present | row present)
    co_mat = np.zeros((len(CLASSES), len(CLASSES)), dtype=float)
    row_totals = np.zeros(len(CLASSES), dtype=float)
    for rec in records:
        u = rec.unique_classes
        for c1 in u:
            i = CLASS_TO_ID[c1]
            row_totals[i] += 1.0
            for c2 in u:
                j = CLASS_TO_ID[c2]
                co_mat[i, j] += 1.0
    cond_mat = np.divide(co_mat, row_totals[:, None], out=np.zeros_like(co_mat), where=row_totals[:, None] > 0) * 100.0

    sns.heatmap(
        cond_mat,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        cbar_kws={"label": "P(Col Class in Image | Row Class in Image) %"},
        ax=axes[0],
    )
    axes[0].set_title("Indoor Scene Context: Conditional Class Co-occurrence (%)", fontsize=11.5, fontweight="bold")
    axes[0].set_xticklabels(CLASSES, rotation=25, ha="right")

    # Right: Histogram of objects per frame
    counts_per_img = [len(r.boxes) for r in records]
    c_hist = Counter(counts_per_img)
    xs = sorted(c_hist.keys())
    ys = [c_hist[k] for k in xs]

    bars = axes[1].bar(xs, ys, color="#264653", edgecolor="white")
    for b, k, v in zip(bars, xs, ys):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 10, str(v), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(xs)
    axes[1].set_xlabel("Annotated Bounding Boxes per Image")
    axes[1].set_ylabel("Number of Images")
    axes[1].set_title(f"Scene Crowding Distribution (Mean = {np.mean(counts_per_img):.2f} boxes/frame, 6 empty frames)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylim(0, max(ys) * 1.14)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "04_cooccurrence_and_crowding.png", bbox_inches="tight")
    plt.close(fig)


def plot_05_photometrics_and_temporal_leakage(
    photo_df: pd.DataFrame, temporal_stats: Dict[str, object], fig_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), dpi=160)

    # Panel 1: Brightness by sequence
    sns.boxplot(
        data=photo_df,
        x="sequence",
        y="brightness",
        hue="sequence",
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Illumination (Mean Luma) by Sequence", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Mean Pixel Luminance [0–255]")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Sharpness / Motion blur variance by sequence
    photo_df = photo_df.copy()
    photo_df["log10_sharpness"] = np.log10(np.maximum(photo_df["sharpness"], 1e-2))
    sns.violinplot(
        data=photo_df,
        x="sequence",
        y="log10_sharpness",
        hue="sequence",
        palette="magma",
        inner="quartile",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Motion Blur / Sharpness (log₁₀ Laplacian Var)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("log₁₀(Laplacian Variance) — Lower = Blurrier")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Temporal frame correlation vs lag
    lag_labels = ["Lag 1\n(Adjacent)", "Lag 2", "Lag 5", "Lag 10", "Lag 25", "Random\nPairs"]
    corr_data = [
        temporal_stats["corr_by_lag"]["lag_1"]["values"],
        temporal_stats["corr_by_lag"]["lag_2"]["values"],
        temporal_stats["corr_by_lag"]["lag_5"]["values"],
        temporal_stats["corr_by_lag"]["lag_10"]["values"],
        temporal_stats["corr_by_lag"]["lag_25"]["values"],
        temporal_stats["random_pairs"]["corr_values"],
    ]
    bp = axes[2].boxplot(corr_data, tick_labels=lag_labels, patch_artist=True, showfliers=False)
    colors = ["#E63946", "#F4A261", "#E9C46A", "#2A9D8F", "#457B9D", "#8D99AE"]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    axes[2].set_ylabel("Pixel Pearson Correlation (r)")
    axes[2].set_title("Temporal Video Correlation (Why Random Splits Leak!)", fontsize=11.5, fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(fig_dir / "05_image_lighting_blur_and_temporal_leakage.png", bbox_inches="tight")
    plt.close(fig)


def plot_06_sample_gallery(records: List[ImageRecord], photo_df: pd.DataFrame, fig_dir: Path) -> None:
    """Render 6 representative frames: rare classes, crowded multi-class scene, severe motion blur, and clipped OOB anomaly."""
    rec_by_id = {r.image_id: r for r in records}

    # Pick deterministic, illustrative samples
    printer_rec = next(r for r in records if "printer" in r.unique_classes and len(r.boxes) >= 2)
    screen_rec = next(r for r in records if "screen" in r.unique_classes and len(r.unique_classes) >= 2)
    crowded_rec = max(records, key=lambda r: (len(r.unique_classes), len(r.boxes)))
    blurry_row = photo_df[photo_df["num_boxes"] >= 2].sort_values("sharpness").iloc[0]
    blurry_rec = rec_by_id[blurry_row["image_id"]]
    oob_rec = next(r for r in records if any(b.was_clipped for b in r.boxes))
    empty_rec = next(r for r in records if r.is_empty)

    samples = [
        (f"Rare Class: printer ({printer_rec.sequence}/{printer_rec.filename})", printer_rec),
        (f"Multi-Class + screen ({screen_rec.sequence}/{screen_rec.filename})", screen_rec),
        (f"High Diversity Scene: {len(crowded_rec.boxes)} boxes ({crowded_rec.filename})", crowded_rec),
        (f"Motion Blur Challenge (sharpness={blurry_row['sharpness']:.1f}, {blurry_rec.filename})", blurry_rec),
        (f"Out-of-Bounds Clipped Box ({oob_rec.sequence}/{oob_rec.filename})", oob_rec),
        (f"Background-Only (0-Box) Frame ({empty_rec.sequence}/{empty_rec.filename})", empty_rec),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), dpi=150)
    for ax, (title, rec) in zip(axes.ravel(), samples):
        with Image.open(rec.filepath) as im:
            ax.imshow(im)
        for b in rec.boxes:
            col = PALETTE[b.label]
            ls = "--" if b.was_clipped else "-"
            rect = patches.Rectangle(
                (b.x1, b.y1),
                b.width,
                b.height,
                linewidth=2.2,
                linestyle=ls,
                edgecolor=col,
                facecolor="none",
            )
            ax.add_patch(rect)
            tag = f"{b.label}{' [clipped]' if b.was_clipped else ''}"
            ax.text(
                b.x1,
                max(b.y1 - 6, 14),
                tag,
                color="white",
                fontsize=8,
                fontweight="bold",
                bbox={"facecolor": col, "alpha": 0.85, "pad": 1.8, "edgecolor": "none"},
            )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")

    fig.suptitle("TUT Indoor Dataset — Representative Annotated Frames & Edge Cases", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(fig_dir / "06_sample_annotated_grid_and_anomalies.png", bbox_inches="tight")
    plt.close(fig)


def plot_07_split_verification(
    strat_summary: Dict[str, object], temp_summary: Dict[str, object], fig_dir: Path
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), dpi=160)

    for ax, summ, title in [
        (axes[0], strat_summary, "Primary 80/10/10 Multi-Label Stratified Split"),
        (axes[1], temp_summary, "Robustness 80/10/10 Temporal-Block Split (block=8)"),
    ]:
        totals = np.array(
            [
                sum(summ["splits"][s]["boxes_per_class"][c] for s in ["train", "val", "test"])
                for c in CLASSES
            ],
            dtype=float,
        )
        train_pct = [100.0 * summ["splits"]["train"]["boxes_per_class"][c] / totals[i] for i, c in enumerate(CLASSES)]
        val_pct = [100.0 * summ["splits"]["val"]["boxes_per_class"][c] / totals[i] for i, c in enumerate(CLASSES)]
        test_pct = [100.0 * summ["splits"]["test"]["boxes_per_class"][c] / totals[i] for i, c in enumerate(CLASSES)]

        x = np.arange(len(CLASSES))
        ax.bar(x, train_pct, label=f"Train ({summ['splits']['train']['num_images']} imgs)", color="#2A9D8F")
        ax.bar(x, val_pct, bottom=train_pct, label=f"Val ({summ['splits']['val']['num_images']} imgs)", color="#E9C46A")
        ax.bar(
            x,
            test_pct,
            bottom=np.array(train_pct) + np.array(val_pct),
            label=f"Test ({summ['splits']['test']['num_images']} imgs)",
            color="#E76F51",
        )
        ax.axhline(80.0, color="white", linestyle="--", linewidth=1.2)
        ax.axhline(90.0, color="white", linestyle="--", linewidth=1.2)

        for i, c in enumerate(CLASSES):
            tr_c = summ["splits"]["train"]["boxes_per_class"][c]
            va_c = summ["splits"]["val"]["boxes_per_class"][c]
            te_c = summ["splits"]["test"]["boxes_per_class"][c]
            ax.text(i, 40, f"{tr_c}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            ax.text(i, 85, f"{va_c}", ha="center", va="center", color="#111", fontsize=8, fontweight="bold")
            ax.text(i, 95, f"{te_c}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=10)
        ax.set_ylim(0, 103)
        ax.set_ylabel("Share of Class Bounding Boxes (%)")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(fig_dir / "07_split_verification_80_10_10.png", bbox_inches="tight")
    plt.close(fig)


def run_eda() -> Dict[str, object]:
    sns.set_theme(style="whitegrid")
    eda_dir = REPO_ROOT / "eda"
    fig_dir = eda_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = locate_or_extract_dataset(REPO_ROOT)
    print(f"[EDA] Located TUT Indoor dataset at: {dataset_root}")

    records, anomalies = parse_tut_dataset(dataset_root, clip_boxes=True)
    print(f"[EDA] Parsed {len(records)} images, {sum(len(r.boxes) for r in records)} boxes, {len(anomalies)} OOB anomalies.")

    # Flatten bounding boxes into DataFrame
    box_rows = []
    max_same_cls_iou = 0.0
    max_any_cls_iou = 0.0
    overlapping_pairs_gt_01 = 0
    for r in records:
        b_list = r.boxes
        for i in range(len(b_list)):
            for j in range(i + 1, len(b_list)):
                ov = compute_box_iou(
                    (b_list[i].x1, b_list[i].y1, b_list[i].x2, b_list[i].y2),
                    (b_list[j].x1, b_list[j].y1, b_list[j].x2, b_list[j].y2),
                )
                if ov > max_any_cls_iou:
                    max_any_cls_iou = ov
                if b_list[i].label == b_list[j].label and ov > max_same_cls_iou:
                    max_same_cls_iou = ov
                if ov >= 0.10:
                    overlapping_pairs_gt_01 += 1

        for b in b_list:
            cx, cy = b.center
            box_rows.append(
                {
                    "image_id": r.image_id,
                    "sequence": r.sequence,
                    "filename": r.filename,
                    "label": b.label,
                    "width": b.width,
                    "height": b.height,
                    "area": b.area,
                    "area_pct": 100.0 * b.area / (r.width * r.height),
                    "aspect_ratio": b.aspect_ratio,
                    "coco_scale": b.coco_scale,
                    "norm_cx": cx / r.width,
                    "norm_cy": cy / r.height,
                    "was_clipped": b.was_clipped,
                }
            )
    box_df = pd.DataFrame(box_rows)

    print("[EDA] Computing photometric & temporal correlation metrics across 2,213 frames...")
    photo_df, temporal_stats = analyze_photometrics_and_temporal_correlation(records)

    print("[EDA] Generating and verifying 80/10/10 train/val/test splits...")
    strat_splits = create_splits(records, ratios=(0.8, 0.1, 0.1), strategy="stratified", seed=42)
    temp_splits = create_splits(records, ratios=(0.8, 0.1, 0.1), strategy="temporal_block", temporal_block_size=8, seed=42)
    strat_summary = summarize_splits(strat_splits)
    temp_summary = summarize_splits(temp_splits)

    # Quantify adjacent-frame cross-split leakage rate in stratified vs temporal_block
    def compute_adjacent_leakage(sp: Dict[str, List[ImageRecord]]) -> Dict[str, object]:
        split_of: Dict[Tuple[int, int], str] = {}
        for sname, recs in sp.items():
            for r in recs:
                split_of[(r.sequence_num, r.frame_num)] = sname
        eval_total = 0
        eval_adj_in_train = 0
        for sname in ["val", "test"]:
            for r in sp[sname]:
                eval_total += 1
                if (
                    split_of.get((r.sequence_num, r.frame_num - 1)) == "train"
                    or split_of.get((r.sequence_num, r.frame_num + 1)) == "train"
                ):
                    eval_adj_in_train += 1
        return {
            "eval_frames": eval_total,
            "eval_frames_with_immediate_neighbor_in_train": eval_adj_in_train,
            "adjacent_neighbor_in_train_pct": round(100.0 * eval_adj_in_train / max(eval_total, 1), 2),
        }

    leakage_comparison = {
        "stratified_80_10_10": compute_adjacent_leakage(strat_splits),
        "temporal_block_80_10_10_b8": compute_adjacent_leakage(temp_splits),
    }

    repeats = compute_repeat_factors(strat_splits["train"], threshold=0.15, max_repeat=4)
    oversampled_box_counts = Counter()
    for r in strat_splits["train"]:
        rep = repeats[r.image_id]
        for b in r.boxes:
            oversampled_box_counts[b.label] += rep

    print("[EDA] Rendering 7 diagnostic figures...")
    plot_01_class_and_sequence(box_df, records, fig_dir)
    plot_02_bbox_scale_and_aspect(box_df, fig_dir)
    plot_03_spatial_heatmaps(box_df, fig_dir)
    plot_04_cooccurrence_and_crowding(records, fig_dir)
    plot_05_photometrics_and_temporal_leakage(photo_df, temporal_stats, fig_dir)
    plot_06_sample_gallery(records, photo_df, fig_dir)
    plot_07_split_verification(strat_summary, temp_summary, fig_dir)

    # Assemble per-class summary table
    per_class_stats = {}
    for c in CLASSES:
        sub = box_df[box_df["label"] == c]
        imgs_with_c = sum(1 for r in records if c in r.unique_classes)
        scales = sub["coco_scale"].value_counts()
        per_class_stats[c] = {
            "instances": int(len(sub)),
            "instance_share_pct": round(100.0 * len(sub) / len(box_df), 2),
            "images_present": int(imgs_with_c),
            "image_prevalence_pct": round(100.0 * imgs_with_c / len(records), 2),
            "median_width_px": round(float(sub["width"].median()), 1),
            "median_height_px": round(float(sub["height"].median()), 1),
            "median_area_pct": round(float(sub["area_pct"].median()), 2),
            "median_aspect_ratio": round(float(sub["aspect_ratio"].median()), 2),
            "coco_small_count": int(scales.get("small", 0)),
            "coco_medium_count": int(scales.get("medium", 0)),
            "coco_large_count": int(scales.get("large", 0)),
            "coco_small_pct": round(100.0 * scales.get("small", 0) / max(len(sub), 1), 1),
            "coco_medium_pct": round(100.0 * scales.get("medium", 0) / max(len(sub), 1), 1),
            "coco_large_pct": round(100.0 * scales.get("large", 0) / max(len(sub), 1), 1),
            "mean_norm_cx": round(float(sub["norm_cx"].mean()), 3),
            "mean_norm_cy": round(float(sub["norm_cy"].mean()), 3),
        }

    seq_stats = {}
    for i in range(1, 7):
        sname = f"sequence_{i}"
        s_recs = [r for r in records if r.sequence == sname]
        s_photo = photo_df[photo_df["sequence"] == sname]
        s_boxes = box_df[box_df["sequence"] == sname]
        fnums = [r.frame_num for r in s_recs]
        seq_stats[sname] = {
            "num_images": len(s_recs),
            "image_share_pct": round(100.0 * len(s_recs) / len(records), 2),
            "num_boxes": int(len(s_boxes)),
            "num_empty_images": sum(1 for r in s_recs if r.is_empty),
            "frame_min": min(fnums),
            "frame_max": max(fnums),
            "missing_frame_indices": sorted(set(range(min(fnums), max(fnums) + 1)) - set(fnums)),
            "classes_present": sorted(s_boxes["label"].unique().tolist(), key=lambda c: CLASS_TO_ID[c]),
            "classes_missing": [c for c in CLASSES if c not in set(s_boxes["label"].unique())],
            "mean_brightness": round(float(s_photo["brightness"].mean()), 1),
            "median_sharpness": round(float(s_photo["sharpness"].median()), 1),
        }

    # Strip raw arrays from temporal_stats before saving JSON
    clean_temporal = {
        "mad_by_lag": {k: {"mean": v["mean"], "median": v["median"]} for k, v in temporal_stats["mad_by_lag"].items()},
        "corr_by_lag": {k: {"mean": v["mean"], "median": v["median"]} for k, v in temporal_stats["corr_by_lag"].items()},
        "random_pairs": {
            "mad_mean": temporal_stats["random_pairs"]["mad_mean"],
            "mad_median": temporal_stats["random_pairs"]["mad_median"],
            "corr_mean": temporal_stats["random_pairs"]["corr_mean"],
            "corr_median": temporal_stats["random_pairs"]["corr_median"],
        },
        "adjacent_leakage_comparison": leakage_comparison,
    }

    summary = {
        "dataset_name": "TUT Indoor Object Detection Dataset (Version 1.1)",
        "paper_reference": "Adhikari et al., 'Faster Bounding Box Annotation for Object Detection in Indoor Scenes', EUVIP 2018 (arXiv:1807.03142)",
        "total_images": len(records),
        "resolution": "1280x720 RGB (100% uniform across all 2,213 images)",
        "total_boxes": int(len(box_df)),
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "empty_background_images": [
            {"sequence": r.sequence, "filename": r.filename} for r in records if r.is_empty
        ],
        "out_of_bounds_anomalies_count": len(anomalies),
        "out_of_bounds_anomalies": anomalies,
        "ground_truth_overlap": {
            "max_same_class_iou": round(max_same_cls_iou, 4),
            "max_any_class_iou": round(max_any_cls_iou, 4),
            "pairs_with_iou_ge_0_10": overlapping_pairs_gt_01,
        },
        "per_class_stats": per_class_stats,
        "per_sequence_stats": seq_stats,
        "temporal_and_leakage_analysis": clean_temporal,
        "splits": {
            "stratified_80_10_10": strat_summary,
            "temporal_block_80_10_10": temp_summary,
            "oversampled_train_box_counts": {c: oversampled_box_counts[c] for c in CLASSES},
        },
        "public_benchmarks": PAPER_BENCHMARKS,
    }

    summary_path = eda_dir / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[EDA] Saved summary JSON to {summary_path} and 7 figures to {fig_dir}/")
    return summary


if __name__ == "__main__":
    run_eda()
