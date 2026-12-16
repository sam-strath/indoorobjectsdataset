"""Dataset parsing, stratified 80/10/10 splitting, and YOLO/COCO export utilities
for the TUT Indoor Object Detection Dataset (Adhikari et al., EUVIP 2018, arXiv:1807.03142).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# Canonical 7 classes ordered by dataset frequency (matches Figure 3 in arXiv:1807.03142)
CLASSES: List[str] = [
    "fireextinguisher",
    "chair",
    "exit",
    "clock",
    "trashbin",
    "screen",
    "printer",
]
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASSES)}

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720

# Published benchmark metrics on the TUT Indoor Object Detection Dataset
PAPER_BENCHMARKS: List[Dict[str, object]] = [
    {
        "source": "Adhikari et al. (2018) [arXiv:1807.03142, Table I]",
        "model": "TensorFlow SSD MobileNet",
        "split": "80/20 sequential per-video",
        "mAP50": 97.73,
        "mAP50_95": None,
        "fps": 27.41,
    },
    {
        "source": "Adhikari et al. (2018) [arXiv:1807.03142, Table I]",
        "model": "RetinaNet (ResNet-50)",
        "split": "80/20 sequential per-video",
        "mAP50": 96.60,
        "mAP50_95": None,
        "fps": 13.00,
    },
    {
        "source": "Adhikari et al. (2018) [arXiv:1807.03142, Table I]",
        "model": "TensorFlow Faster R-CNN (ResNet-50)",
        "split": "80/20 sequential per-video",
        "mAP50": 96.54,
        "mAP50_95": None,
        "fps": 11.80,
    },
    {
        "source": "Adhikari et al. (2018) [arXiv:1807.03142, Table I]",
        "model": "RetinaNet (ResNet-101)",
        "split": "80/20 sequential per-video",
        "mAP50": 95.93,
        "mAP50_95": None,
        "fps": 9.64,
    },
    {
        "source": "Adhikari et al. (2018) [arXiv:1807.03142, Table I]",
        "model": "RetinaNet (VGG-16)",
        "split": "80/20 sequential per-video",
        "mAP50": 95.67,
        "mAP50_95": None,
        "fps": 9.79,
    },
    {
        "source": "Adhikari et al. (2018) [arXiv:1807.03142, Table I]",
        "model": "TensorFlow Faster R-CNN (ResNet-101)",
        "split": "80/20 sequential per-video",
        "mAP50": 95.06,
        "mAP50_95": None,
        "fps": 9.69,
    },
    {
        "source": "Adhikari et al. (2018) [arXiv:1807.03142, Table I]",
        "model": "RetinaNet (VGG-19)",
        "split": "80/20 sequential per-video",
        "mAP50": 94.57,
        "mAP50_95": None,
        "fps": 8.66,
    },
    {
        "source": "Asim et al. (2026) [CMC, Optimized YOLOv9]",
        "model": "Fine-Tuned YOLOv9s + Albumentations",
        "split": "RGB TUT Indoor split",
        "mAP50": 99.10,
        "mAP50_95": 88.70,
        "fps": None,
    },
]


@dataclass
class BoundingBox:
    """Single bounding box in pixel coordinates [x1, y1, x2, y2]."""

    label: str
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    raw_left: int
    raw_top: int
    raw_width: int
    raw_height: int
    was_clipped: bool = False

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(self.height, 1e-6)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x1 + 0.5 * self.width, self.y1 + 0.5 * self.height)

    @property
    def coco_scale(self) -> str:
        """COCO object scale bucket based on pixel area."""
        a = self.area
        if a < 32.0 * 32.0:
            return "small"
        if a < 96.0 * 96.0:
            return "medium"
        return "large"

    def to_yolo(self, img_w: int = DEFAULT_WIDTH, img_h: int = DEFAULT_HEIGHT) -> Tuple[int, float, float, float, float]:
        cx, cy = self.center
        return (
            self.class_id,
            min(max(cx / img_w, 0.0), 1.0),
            min(max(cy / img_h, 0.0), 1.0),
            min(max(self.width / img_w, 0.0), 1.0),
            min(max(self.height / img_h, 0.0), 1.0),
        )


@dataclass
class ImageRecord:
    """Metadata and annotations for a single video frame in TUT Indoor."""

    image_id: str
    sequence: str
    sequence_num: int
    frame_num: int
    filename: str
    filepath: str
    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT
    boxes: List[BoundingBox] = field(default_factory=list)

    @property
    def unique_classes(self) -> List[str]:
        return sorted({b.label for b in self.boxes}, key=lambda c: CLASS_TO_ID[c])

    @property
    def is_empty(self) -> bool:
        return len(self.boxes) == 0


def _is_valid_dataset_inner_root(candidate: Path) -> bool:
    return (
        candidate.is_dir()
        and (candidate / "annotation").is_dir()
        and (candidate / "sequence_1").is_dir()
    )


def locate_or_extract_dataset(search_dir: str | Path = ".") -> Path:
    """Locate the inner TUT Indoor dataset folder containing `annotation/` and `sequence_1..6/`.

    Automatically extracts `Indoor Object Detection Dataset.zip` if the extracted directory
    is not yet present (handy on remote Jupyter servers or Google Colab).
    """
    base = Path(search_dir).expanduser().resolve()

    env_dir = os.environ.get("INDOOR_DATASET_DIR")
    candidates: List[Path] = []
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        candidates.extend([p, p / "Indoor Object Detection Dataset", p / "Indoor Object Detection Dataset" / "Indoor Object Detection Dataset"])

    for root in [base, base.parent]:
        candidates.extend(
            [
                root,
                root / "Indoor Object Detection Dataset",
                root / "Indoor Object Detection Dataset" / "Indoor Object Detection Dataset",
                root / "data" / "Indoor Object Detection Dataset",
                root / "data" / "Indoor Object Detection Dataset" / "Indoor Object Detection Dataset",
            ]
        )

    for cand in candidates:
        if _is_valid_dataset_inner_root(cand):
            return cand

    # Check for zip archive to extract automatically
    zip_candidates = [
        base / "Indoor Object Detection Dataset.zip",
        base.parent / "Indoor Object Detection Dataset.zip",
        base / "data" / "Indoor Object Detection Dataset.zip",
    ]
    for zpath in zip_candidates:
        if zpath.is_file():
            target_dir = zpath.parent / "Indoor Object Detection Dataset"
            print(f"Extracting {zpath} -> {target_dir} ...")
            with zipfile.ZipFile(zpath, "r") as zf:
                for member in zf.namelist():
                    if member.endswith(":Zone.Identifier"):
                        continue
                    zf.extract(member, target_dir)
            for sub in [target_dir, target_dir / "Indoor Object Detection Dataset"]:
                if _is_valid_dataset_inner_root(sub):
                    return sub

    raise FileNotFoundError(
        f"Could not locate 'Indoor Object Detection Dataset' (with annotation/ and sequence_1..6/) "
        f"under {base}. Place 'Indoor Object Detection Dataset.zip' or the extracted folder in the "
        f"repository root, or set INDOOR_DATASET_DIR."
    )


def parse_tut_dataset(
    dataset_root: str | Path,
    img_width: int = DEFAULT_WIDTH,
    img_height: int = DEFAULT_HEIGHT,
    clip_boxes: bool = True,
) -> Tuple[List[ImageRecord], List[Dict[str, object]]]:
    """Parse all 6 Dlib XML sequence annotation files into ImageRecord objects.

    Returns:
        records: Deterministically sorted list of all 2,213 ImageRecords.
        anomalies: List of out-of-bounds or malformed box dicts found (and clipped).
    """
    root = Path(dataset_root).resolve()
    ann_dir = root / "annotation"
    if not ann_dir.is_dir():
        root = locate_or_extract_dataset(root)
        ann_dir = root / "annotation"

    records: List[ImageRecord] = []
    anomalies: List[Dict[str, object]] = []

    for seq_num in range(1, 7):
        seq_name = f"sequence_{seq_num}"
        seq_dir = root / seq_name
        xml_path = ann_dir / f"annotation_s{seq_num}.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing XML annotation file: {xml_path}")

        tree = ET.parse(xml_path)
        images_el = tree.getroot().find("images")
        if images_el is None:
            raise ValueError(f"Malformed XML without <images> tag: {xml_path}")

        seq_records: List[ImageRecord] = []
        for img_el in images_el.findall("image"):
            fname = img_el.attrib["file"].strip()
            fpath = seq_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Annotated image missing on disk: {fpath}")

            m = re.search(r"frame_s(\d+)_(\d+)\.jpg$", fname)
            frame_num = int(m.group(2)) if m else 0
            image_id = f"s{seq_num}_{frame_num:04d}"

            boxes: List[BoundingBox] = []
            for box_el in img_el.findall("box"):
                raw_top = int(box_el.attrib["top"])
                raw_left = int(box_el.attrib["left"])
                raw_w = int(box_el.attrib["width"])
                raw_h = int(box_el.attrib["height"])
                label_el = box_el.find("label")
                if label_el is None or not label_el.text:
                    continue
                label = label_el.text.strip()
                if label not in CLASS_TO_ID:
                    raise ValueError(f"Unexpected class label '{label}' in {xml_path}")

                x1_raw, y1_raw = float(raw_left), float(raw_top)
                x2_raw, y2_raw = float(raw_left + raw_w), float(raw_top + raw_h)

                out_of_bounds = (
                    x1_raw < 0.0
                    or y1_raw < 0.0
                    or x2_raw > float(img_width)
                    or y2_raw > float(img_height)
                    or raw_w <= 0
                    or raw_h <= 0
                )

                if clip_boxes:
                    x1 = min(max(x1_raw, 0.0), float(img_width))
                    y1 = min(max(y1_raw, 0.0), float(img_height))
                    x2 = min(max(x2_raw, 0.0), float(img_width))
                    y2 = min(max(y2_raw, 0.0), float(img_height))
                else:
                    x1, y1, x2, y2 = x1_raw, y1_raw, x2_raw, y2_raw

                if out_of_bounds:
                    anomalies.append(
                        {
                            "sequence": seq_name,
                            "filename": fname,
                            "label": label,
                            "raw_bbox_xywh": [raw_left, raw_top, raw_w, raw_h],
                            "raw_bbox_xyxy": [x1_raw, y1_raw, x2_raw, y2_raw],
                            "clipped_bbox_xyxy": [x1, y1, x2, y2],
                        }
                    )

                if (x2 - x1) >= 1.0 and (y2 - y1) >= 1.0:
                    boxes.append(
                        BoundingBox(
                            label=label,
                            class_id=CLASS_TO_ID[label],
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            raw_left=raw_left,
                            raw_top=raw_top,
                            raw_width=raw_w,
                            raw_height=raw_h,
                            was_clipped=out_of_bounds and clip_boxes,
                        )
                    )

            seq_records.append(
                ImageRecord(
                    image_id=image_id,
                    sequence=seq_name,
                    sequence_num=seq_num,
                    frame_num=frame_num,
                    filename=fname,
                    filepath=str(fpath),
                    width=img_width,
                    height=img_height,
                    boxes=boxes,
                )
            )

        seq_records.sort(key=lambda r: r.frame_num)
        records.extend(seq_records)

    return records, anomalies


def _iterative_multilabel_split(
    groups: List[List[ImageRecord]],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> Dict[str, List[ImageRecord]]:
    """Iterative multi-label stratification (Sechidis et al., 2011) adapted for object detection
    image groups (single frames when block_size=1, or contiguous temporal blocks when block_size>1).

    Balances:
      1. Exact total image count matching 80% / 10% / 10%
      2. All 7 object classes proportionally across train, val, and test
      3. All 6 video sequences proportionally across train, val, and test
    """
    rng = np.random.default_rng(seed)
    total_images = sum(len(g) for g in groups)
    n_val = int(round(total_images * ratios[1]))
    n_test = int(round(total_images * ratios[2]))
    n_train = total_images - n_val - n_test
    target_imgs = np.array([n_train, n_val, n_test], dtype=float)
    split_names = ["train", "val", "test"]

    # Build multi-label indicator matrix over [7 classes + 6 sequences + 1 empty_indicator]
    n_features = len(CLASSES) + 6 + 1
    group_feats = np.zeros((len(groups), n_features), dtype=float)
    group_sizes = np.array([len(g) for g in groups], dtype=int)

    for gi, grp in enumerate(groups):
        for rec in grp:
            group_feats[gi, len(CLASSES) + (rec.sequence_num - 1)] += 1.0
            if rec.is_empty:
                group_feats[gi, -1] += 1.0
            for cls_name in rec.unique_classes:
                group_feats[gi, CLASS_TO_ID[cls_name]] += 1.0

    # Desired feature counts per split
    total_feat = group_feats.sum(axis=0)
    desired_feat = np.outer(np.array(ratios, dtype=float), total_feat)  # shape (3, n_features)
    desired_imgs = target_imgs.copy()
    assigned = -np.ones(len(groups), dtype=int)

    unassigned = set(range(len(groups)))
    while unassigned:
        # Find rarest remaining positive feature across unassigned groups
        rem_idx = sorted(unassigned)
        rem_feats = (group_feats[rem_idx] > 0).sum(axis=0)
        pos_feats = [f for f in range(n_features) if rem_feats[f] > 0]
        if pos_feats:
            rarest_f = min(pos_feats, key=lambda f: (rem_feats[f], f))
            candidates = [gi for gi in rem_idx if group_feats[gi, rarest_f] > 0]
        else:
            rarest_f = None
            candidates = rem_idx

        # Shuffle candidates deterministically to break ties randomly
        perm = rng.permutation(len(candidates))
        for pi in perm:
            gi = candidates[int(pi)]
            if gi not in unassigned:
                continue

            # Only consider splits that still need images (unless all full due to block rounding)
            valid_splits = [s for s in range(3) if desired_imgs[s] >= group_sizes[gi]]
            if not valid_splits:
                valid_splits = [s for s in range(3) if desired_imgs[s] > 0] or [0, 1, 2]

            if rarest_f is not None:
                best_score = max(desired_feat[s, rarest_f] for s in valid_splits)
                tied = [s for s in valid_splits if abs(desired_feat[s, rarest_f] - best_score) < 1e-6]
            else:
                tied = valid_splits

            if len(tied) > 1:
                best_img_need = max(desired_imgs[s] for s in tied)
                tied = [s for s in tied if abs(desired_imgs[s] - best_img_need) < 1e-6]

            chosen = int(rng.choice(tied))
            assigned[gi] = chosen
            unassigned.remove(gi)
            desired_imgs[chosen] -= group_sizes[gi]
            desired_feat[chosen] -= group_feats[gi]

    splits: Dict[str, List[ImageRecord]] = {name: [] for name in split_names}
    for gi, grp in enumerate(groups):
        splits[split_names[int(assigned[gi])]].extend(grp)

    for name in split_names:
        splits[name].sort(key=lambda r: (r.sequence_num, r.frame_num))

    return splits


def create_splits(
    records: Sequence[ImageRecord],
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    strategy: str = "stratified",
    temporal_block_size: int = 20,
    val_sequence: int = 2,
    test_sequence: int = 6,
    seed: int = 42,
) -> Dict[str, List[ImageRecord]]:
    """Split TUT Indoor records into ~80% train / ~10% val / ~10% test with all 7 classes in every split.

    Args:
        records: Parsed list of 2,213 ImageRecord instances.
        ratios: (train_ratio, val_ratio, test_ratio), must sum to 1.0 (used by stratified & temporal_block).
        strategy:
            - "stratified": Frame-level iterative multi-label stratification across all 7 classes
              and 6 sequences (yields exact 1771 / 221 / 221 split and matches public benchmark protocol).
            - "sequence": Whole-sequence holdout with zero cross-video temporal leakage. Defaults to
              Train = seq {1,3,4,5} (1,809 imgs, 81.74%), Val = sequence_2 (217 imgs, 9.81%, all 7 classes,
              23 printers), Test = sequence_6 (187 imgs, 8.45%, all 7 classes).
            - "temporal_block": Contiguous temporal chunks of `temporal_block_size` frames per sequence
              stratified across train/val/test to minimize adjacent-frame video correlation while
              preserving all 7 classes in every split.
        temporal_block_size: Number of contiguous frames per chunk when strategy="temporal_block".
        val_sequence: Sequence ID (1..6) held out as Validation when strategy="sequence" (default 2).
        test_sequence: Sequence ID (1..6) held out as Test when strategy="sequence" (default 6).
        seed: Random seed for deterministic reproducibility.
    """
    if strategy == "sequence":
        if val_sequence == test_sequence:
            raise ValueError("val_sequence and test_sequence must be distinct sequences.")
        splits: Dict[str, List[ImageRecord]] = {"train": [], "val": [], "test": []}
        for r in records:
            if r.sequence_num == val_sequence:
                splits["val"].append(r)
            elif r.sequence_num == test_sequence:
                splits["test"].append(r)
            else:
                splits["train"].append(r)
        for name in ["train", "val", "test"]:
            splits[name].sort(key=lambda r: (r.sequence_num, r.frame_num))
        validate_splits(splits, expected_total=len(records))
        return splits

    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    if strategy == "stratified":
        groups = [[r] for r in records]
    elif strategy == "temporal_block":
        by_seq: Dict[int, List[ImageRecord]] = defaultdict(list)
        for r in records:
            by_seq[r.sequence_num].append(r)
        groups = []
        for s_num in sorted(by_seq):
            seq_list = sorted(by_seq[s_num], key=lambda x: x.frame_num)
            for idx in range(0, len(seq_list), temporal_block_size):
                groups.append(seq_list[idx : idx + temporal_block_size])
    else:
        raise ValueError(
            f"Unknown split strategy '{strategy}'. Choose 'stratified', 'sequence', or 'temporal_block'."
        )

    splits = _iterative_multilabel_split(groups, ratios=ratios, seed=seed)
    validate_splits(splits, expected_total=len(records))
    return splits


def validate_splits(splits: Dict[str, List[ImageRecord]], expected_total: Optional[int] = None) -> None:
    """Verify zero data leakage across splits and 100% class coverage in train, val, and test."""
    required_keys = {"train", "val", "test"}
    if set(splits.keys()) != required_keys:
        raise AssertionError(f"Expected split keys {required_keys}, got {set(splits.keys())}")

    ids_by_split = {k: {r.image_id for r in v} for k, v in splits.items()}
    if ids_by_split["train"] & ids_by_split["val"]:
        raise AssertionError("Leakage detected between train and val!")
    if ids_by_split["train"] & ids_by_split["test"]:
        raise AssertionError("Leakage detected between train and test!")
    if ids_by_split["val"] & ids_by_split["test"]:
        raise AssertionError("Leakage detected between val and test!")

    total = sum(len(v) for v in splits.values())
    if expected_total is not None and total != expected_total:
        raise AssertionError(f"Split total {total} != expected {expected_total}")

    for split_name, recs in splits.items():
        present_classes = {b.label for r in recs for b in r.boxes}
        missing = set(CLASSES) - present_classes
        if missing:
            raise AssertionError(f"Split '{split_name}' is missing classes: {sorted(missing)}")


def summarize_splits(splits: Dict[str, List[ImageRecord]]) -> Dict[str, object]:
    """Return detailed image and per-class instance counts across train/val/test."""
    total_imgs = sum(len(v) for v in splits.values())
    summary: Dict[str, object] = {"total_images": total_imgs, "splits": {}}

    for sname in ["train", "val", "test"]:
        recs = splits[sname]
        box_counts = Counter(b.label for r in recs for b in r.boxes)
        img_class_counts = Counter(c for r in recs for c in r.unique_classes)
        seq_counts = Counter(r.sequence for r in recs)
        summary["splits"][sname] = {
            "num_images": len(recs),
            "image_pct": round(100.0 * len(recs) / max(total_imgs, 1), 2),
            "num_empty_images": sum(1 for r in recs if r.is_empty),
            "total_boxes": sum(box_counts.values()),
            "boxes_per_class": {c: box_counts[c] for c in CLASSES},
            "images_per_class": {c: img_class_counts[c] for c in CLASSES},
            "images_per_sequence": {f"sequence_{i}": seq_counts[f"sequence_{i}"] for i in range(1, 7)},
        }
    return summary


def compute_repeat_factors(
    train_records: Sequence[ImageRecord],
    threshold: float = 0.15,
    max_repeat: int = 4,
) -> Dict[str, int]:
    """Compute LVIS-style integer Repeat Factor Sampling weights per training image.

    Uses r_c = min(max_repeat, max(1, ceil(sqrt(threshold / f_c)))) where f_c is the
    fraction of training images containing class c. Boosts gradient exposure for rare
    classes (`printer`, `screen`, `trashbin`, `clock`) to maximize unweighted 7-class mAP.
    """
    n_imgs = max(len(train_records), 1)
    img_freq: Dict[str, float] = {}
    for cls_name in CLASSES:
        count = sum(1 for r in train_records if cls_name in r.unique_classes)
        img_freq[cls_name] = max(count / n_imgs, 1e-6)

    class_repeat: Dict[str, int] = {
        cls_name: min(max_repeat, max(1, int(math.ceil(math.sqrt(threshold / freq)))))
        for cls_name, freq in img_freq.items()
    }

    image_repeats: Dict[str, int] = {}
    for r in train_records:
        if r.is_empty:
            image_repeats[r.image_id] = 1
        else:
            image_repeats[r.image_id] = max(class_repeat[c] for c in r.unique_classes)
    return image_repeats


def _write_or_resize_image(
    src_img: Path,
    dst_img: Path,
    target_size: Optional[Tuple[int, int]],
    use_symlinks: bool,
    jpeg_quality: int = 92,
) -> None:
    if target_size is not None:
        with Image.open(src_img) as im:
            resized = im.resize(target_size, Image.Resampling.BILINEAR)
            resized.save(dst_img, format="JPEG", quality=jpeg_quality)
    elif use_symlinks:
        try:
            os.symlink(src_img, dst_img)
        except OSError:
            shutil.copy2(src_img, dst_img)
    else:
        shutil.copy2(src_img, dst_img)


def scale_record(rec: ImageRecord, new_width: int, new_height: int, new_filepath: Optional[str] = None) -> ImageRecord:
    """Return a copy of ImageRecord with bounding boxes scaled to (new_width, new_height)."""
    sx = new_width / float(rec.width)
    sy = new_height / float(rec.height)
    scaled_boxes = [
        replace(
            b,
            x1=b.x1 * sx,
            y1=b.y1 * sy,
            x2=b.x2 * sx,
            y2=b.y2 * sy,
        )
        for b in rec.boxes
    ]
    return replace(
        rec,
        filepath=new_filepath if new_filepath is not None else rec.filepath,
        width=new_width,
        height=new_height,
        boxes=scaled_boxes,
    )


def export_yolo_dataset(
    splits: Dict[str, List[ImageRecord]],
    output_dir: str | Path,
    use_symlinks: bool = True,
    target_width: Optional[int] = None,
    oversample_threshold: float = 0.15,
    max_repeat: int = 4,
    num_workers: int = 8,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Export train/val/test splits into Ultralytics YOLO/RT-DETR format, optionally pre-downscaling images.

    Args:
        splits: Dict mapping 'train', 'val', 'test' to lists of ImageRecords.
        output_dir: Destination folder for images/, labels/, manifests, and YAML configs.
        use_symlinks: Symlink original images when target_width is None (ignored when downscaling).
        target_width: Optional downscaled width in pixels (e.g. 640 -> produces 640x360 JPEGs on disk,
            cutting image pixel count and dataloader decode cost by 4x).
        oversample_threshold: Repeat-factor sampling frequency threshold for rare training classes.
        max_repeat: Maximum integer repeat factor per training image.
        num_workers: Thread pool workers for parallel image downscaling.
        overwrite: Force full rebuild even if matching dataset export already exists on disk.

    Returns:
        Dict with paths ('root', 'dataset_yaml', 'dataset_oversampled_yaml', 'split_summary')
        and 'exported_splits' containing ImageRecords pointing to the exported (and scaled) images.
    """
    out = Path(output_dir).expanduser().resolve()
    first_rec = splits["train"][0]
    if target_width is not None and target_width != first_rec.width:
        exp_w = int(target_width)
        exp_h = max(1, int(round(first_rec.height * (target_width / float(first_rec.width)))))
    else:
        exp_w, exp_h = first_rec.width, first_rec.height
    expected_res_tag = f"{exp_w}x{exp_h}"

    # Reuse existing export if resolution and image counts already match (preserves Ultralytics .cache when resuming!)
    summary_file = out / "split_summary.json"
    if (
        not overwrite
        and summary_file.is_file()
        and (out / "dataset.yaml").is_file()
        and (out / "dataset_oversampled.yaml").is_file()
    ):
        try:
            existing_meta = json.loads(summary_file.read_text(encoding="utf-8"))
            expected_total = sum(len(v) for v in splits.values())
            if (
                existing_meta.get("exported_resolution") in {expected_res_tag, None}
                and existing_meta.get("total_images") == expected_total
                and existing_meta.get("splits", {}).get("val", {}).get("num_images") == len(splits["val"])
                and existing_meta.get("splits", {}).get("test", {}).get("num_images") == len(splits["test"])
            ):
                cached_splits: Dict[str, List[ImageRecord]] = {"train": [], "val": [], "test": []}
                all_exist = True
                for sname in ["train", "val", "test"]:
                    for rec in splits[sname]:
                        dst_img = out / "images" / sname / f"{Path(rec.filename).stem}.jpg"
                        if not dst_img.exists():
                            all_exist = False
                            break
                        if exp_w != rec.width or exp_h != rec.height:
                            cached_splits[sname].append(scale_record(rec, exp_w, exp_h, new_filepath=str(dst_img)))
                        else:
                            cached_splits[sname].append(replace(rec, filepath=str(dst_img)))
                if all_exist:
                    return {
                        "root": out,
                        "dataset_yaml": out / "dataset.yaml",
                        "dataset_oversampled_yaml": out / "dataset_oversampled.yaml",
                        "split_summary": summary_file,
                        "exported_splits": cached_splits,
                        "exported_resolution": (exp_w, exp_h),
                    }
        except Exception:
            pass

    if out.exists():
        shutil.rmtree(out)

    manifest_paths: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    exported_splits: Dict[str, List[ImageRecord]] = {"train": [], "val": [], "test": []}
    resize_jobs: List[Tuple[Path, Path, Optional[Tuple[int, int]]]] = []

    for split_name in ["train", "val", "test"]:
        img_dir = out / "images" / split_name
        lbl_dir = out / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for rec in splits[split_name]:
            stem = Path(rec.filename).stem  # e.g., frame_s1_101 (already unique across dataset)
            dst_img = img_dir / f"{stem}.jpg"
            dst_lbl = lbl_dir / f"{stem}.txt"
            src_img = Path(rec.filepath).resolve()

            if target_width is not None and target_width != rec.width:
                scale = target_width / float(rec.width)
                new_w = int(target_width)
                new_h = max(1, int(round(rec.height * scale)))
                target_sz: Optional[Tuple[int, int]] = (new_w, new_h)
                exp_rec = scale_record(rec, new_w, new_h, new_filepath=str(dst_img))
            else:
                target_sz = None
                exp_rec = replace(rec, filepath=str(dst_img))

            resize_jobs.append((src_img, dst_img, target_sz))
            exported_splits[split_name].append(exp_rec)

            lines: List[str] = []
            for box in exp_rec.boxes:
                cid, cx, cy, bw, bh = box.to_yolo(exp_rec.width, exp_rec.height)
                lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            manifest_paths[split_name].append(str(dst_img))

    # Execute symlinking/copying/downscaling in parallel threads (Pillow releases the GIL during JPEG decode/resize/encode)
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        futures = [
            pool.submit(_write_or_resize_image, src_p, dst_p, t_sz, use_symlinks)
            for src_p, dst_p, t_sz in resize_jobs
        ]
        for fut in futures:
            fut.result()

    # Write standard split manifests
    for split_name, paths in manifest_paths.items():
        (out / f"{split_name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    # Write Repeat-Factor Oversampled training manifest
    repeats = compute_repeat_factors(
        exported_splits["train"], threshold=oversample_threshold, max_repeat=max_repeat
    )
    oversampled_paths: List[str] = []
    for rec, img_path in zip(exported_splits["train"], manifest_paths["train"]):
        rep = repeats.get(rec.image_id, 1)
        oversampled_paths.extend([img_path] * rep)
    (out / "train_oversampled.txt").write_text("\n".join(oversampled_paths) + "\n", encoding="utf-8")

    names_yaml = "\n".join(f"  {idx}: {cname}" for idx, cname in enumerate(CLASSES))
    sample_rec = exported_splits["train"][0]
    res_tag = f"{sample_rec.width}x{sample_rec.height}"

    yaml_standard = out / "dataset.yaml"
    yaml_standard.write_text(
        f"# TUT Indoor Object Detection Dataset (80/10/10 Stratified Split @ {res_tag})\n"
        f"path: {out}\n"
        f"train: train.txt\n"
        f"val: val.txt\n"
        f"test: test.txt\n"
        f"nc: {len(CLASSES)}\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )

    yaml_oversampled = out / "dataset_oversampled.yaml"
    yaml_oversampled.write_text(
        f"# TUT Indoor Object Detection Dataset (Rare-Class Oversampled Train, Exact 10% Val & 10% Test @ {res_tag})\n"
        f"path: {out}\n"
        f"train: train_oversampled.txt\n"
        f"val: val.txt\n"
        f"test: test.txt\n"
        f"nc: {len(CLASSES)}\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )

    # Save split metadata JSON for exact reproducibility & auditing
    meta = summarize_splits(exported_splits)
    meta["exported_resolution"] = res_tag
    meta["oversampled_train_entries"] = len(oversampled_paths)
    (out / "split_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "root": out,
        "dataset_yaml": yaml_standard,
        "dataset_oversampled_yaml": yaml_oversampled,
        "split_summary": out / "split_summary.json",
        "exported_splits": exported_splits,
        "exported_resolution": (sample_rec.width, sample_rec.height),
    }


def export_coco_json(splits: Dict[str, List[ImageRecord]], output_dir: str | Path) -> Dict[str, Path]:
    """Export COCO-format JSON annotation files for Faster R-CNN / RetinaNet / DETR / pycocotools."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": idx + 1, "name": cname, "supercategory": "indoor_object"}
        for idx, cname in enumerate(CLASSES)
    ]

    written: Dict[str, Path] = {}
    ann_id = 1
    img_num_id = 1
    for split_name in ["train", "val", "test"]:
        images_json = []
        annotations_json = []
        for rec in splits[split_name]:
            images_json.append(
                {
                    "id": img_num_id,
                    "file_name": f"{rec.sequence}/{rec.filename}",
                    "filepath": rec.filepath,
                    "width": rec.width,
                    "height": rec.height,
                    "sequence": rec.sequence,
                    "frame_num": rec.frame_num,
                }
            )
            for box in rec.boxes:
                annotations_json.append(
                    {
                        "id": ann_id,
                        "image_id": img_num_id,
                        "category_id": box.class_id + 1,
                        "bbox": [round(box.x1, 2), round(box.y1, 2), round(box.width, 2), round(box.height, 2)],
                        "area": round(box.area, 2),
                        "iscrowd": 0,
                    }
                )
                ann_id += 1
            img_num_id += 1

        coco_dict = {
            "info": {
                "description": "TUT Indoor Object Detection Dataset (Adhikari et al., 2018)",
                "version": "1.1",
                "year": 2018,
            },
            "licenses": [],
            "categories": categories,
            "images": images_json,
            "annotations": annotations_json,
        }
        dest = out / f"instances_{split_name}.json"
        dest.write_text(json.dumps(coco_dict, indent=2), encoding="utf-8")
        written[split_name] = dest

    return written
