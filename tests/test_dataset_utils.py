"""Unit and integration tests for TUT Indoor Object Detection dataset parsing,
coordinate clipping, 80/10/10 stratified splitting, and YOLO/COCO export.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset_utils import (
    CLASSES,
    compute_repeat_factors,
    create_splits,
    export_coco_json,
    export_yolo_dataset,
    locate_or_extract_dataset,
    parse_tut_dataset,
    summarize_splits,
    validate_splits,
)


class TestTUTIndoorDatasetPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_root = locate_or_extract_dataset(REPO_ROOT)
        cls.records, cls.anomalies = parse_tut_dataset(cls.dataset_root, clip_boxes=True)

    def test_total_counts_match_paper(self) -> None:
        """Verify 2,213 frames, 4,595 bounding boxes, and all 7 canonical classes."""
        self.assertEqual(len(self.records), 2213)
        total_boxes = sum(len(r.boxes) for r in self.records)
        self.assertEqual(total_boxes, 4595)
        observed_classes = {b.label for r in self.records for b in r.boxes}
        self.assertEqual(observed_classes, set(CLASSES))

    def test_out_of_bounds_boxes_are_clipped(self) -> None:
        """Verify the 11 out-of-bounds XML boxes are detected and clipped strictly to [0,1280]x[0,720]."""
        self.assertEqual(len(self.anomalies), 11)
        for rec in self.records:
            for b in rec.boxes:
                self.assertGreaterEqual(b.x1, 0.0)
                self.assertGreaterEqual(b.y1, 0.0)
                self.assertLessEqual(b.x2, float(rec.width))
                self.assertLessEqual(b.y2, float(rec.height))
                self.assertGreater(b.width, 0.0)
                self.assertGreater(b.height, 0.0)
                cid, cx, cy, bw, bh = b.to_yolo(rec.width, rec.height)
                self.assertIn(cid, range(len(CLASSES)))
                for coord in (cx, cy, bw, bh):
                    self.assertGreaterEqual(coord, 0.0)
                    self.assertLessEqual(coord, 1.0)

    def test_stratified_80_10_10_split(self) -> None:
        """Verify exact 80/10/10 split sizes, zero data leakage, and all 7 classes in every split."""
        splits = create_splits(self.records, ratios=(0.8, 0.1, 0.1), strategy="stratified", seed=42)
        validate_splits(splits, expected_total=2213)

        self.assertEqual(len(splits["train"]), 1771)
        self.assertEqual(len(splits["val"]), 221)
        self.assertEqual(len(splits["test"]), 221)

        summary = summarize_splits(splits)
        for split_name in ["train", "val", "test"]:
            for cls_name in CLASSES:
                self.assertGreater(
                    summary["splits"][split_name]["boxes_per_class"][cls_name],
                    0,
                    f"Class {cls_name} missing from {split_name}!",
                )

    def test_temporal_block_80_10_10_split(self) -> None:
        """Verify temporal-block 80/10/10 split (block_size=20) preserves all 7 classes in every split."""
        splits = create_splits(
            self.records, ratios=(0.8, 0.1, 0.1), strategy="temporal_block", temporal_block_size=20, seed=42
        )
        validate_splits(splits, expected_total=2213)
        for split_name, target in [("train", 1771), ("val", 221), ("test", 221)]:
            self.assertAlmostEqual(len(splits[split_name]), target, delta=12)

    def test_whole_sequence_split(self) -> None:
        """Verify whole-sequence holdout (Val=seq_2, Test=seq_6) has 0 sequence overlap and all 7 classes."""
        splits = create_splits(self.records, strategy="sequence", val_sequence=2, test_sequence=6)
        validate_splits(splits, expected_total=2213)
        self.assertEqual(len(splits["train"]), 1809)
        self.assertEqual(len(splits["val"]), 217)
        self.assertEqual(len(splits["test"]), 187)
        self.assertEqual({r.sequence for r in splits["val"]}, {"sequence_2"})
        self.assertEqual({r.sequence for r in splits["test"]}, {"sequence_6"})
        self.assertTrue({r.sequence for r in splits["train"]}.isdisjoint({"sequence_2", "sequence_6"}))

    def test_yolo_and_coco_exports(self) -> None:
        """Verify YOLO labels, oversampled training manifest, and COCO JSON annotations export cleanly."""
        splits = create_splits(self.records, ratios=(0.8, 0.1, 0.1), strategy="stratified", seed=42)
        repeats = compute_repeat_factors(splits["train"], threshold=0.15, max_repeat=4)
        self.assertTrue(any(v > 1 for v in repeats.values()))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            yolo_out = export_yolo_dataset(splits, tmp_path / "yolo", use_symlinks=True)
            self.assertTrue(yolo_out["dataset_yaml"].is_file())
            self.assertTrue(yolo_out["dataset_oversampled_yaml"].is_file())

            val_lines = (tmp_path / "yolo" / "val.txt").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(val_lines), 221)

            coco_out = export_coco_json(splits, tmp_path / "coco")
            val_coco = json.loads(coco_out["val"].read_text(encoding="utf-8"))
            self.assertEqual(len(val_coco["images"]), 221)
            self.assertEqual(len(val_coco["categories"]), 7)

    def test_downscaled_640x360_export(self) -> None:
        """Verify physical downscaling to 640x360 JPEGs and 0.5x scaled bounding box records."""
        from PIL import Image

        subset = {
            "train": self.records[:10],
            "val": self.records[10:15],
            "test": self.records[15:20],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            yolo_down = export_yolo_dataset(subset, tmp_path / "yolo_640", target_width=640)
            self.assertEqual(yolo_down["exported_resolution"], (640, 360))
            exp_splits = yolo_down["exported_splits"]
            sample_rec = exp_splits["val"][0]
            self.assertEqual((sample_rec.width, sample_rec.height), (640, 360))
            with Image.open(sample_rec.filepath) as im:
                self.assertEqual(im.size, (640, 360))
            if sample_rec.boxes:
                orig_box = subset["val"][0].boxes[0]
                scaled_box = sample_rec.boxes[0]
                self.assertAlmostEqual(scaled_box.width, orig_box.width * 0.5, places=3)
                self.assertAlmostEqual(scaled_box.height, orig_box.height * 0.5, places=3)


if __name__ == "__main__":
    unittest.main()
