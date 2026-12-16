"""Real-time YOLO object detection engine supporting hot-swappable checkpoints,
standard rectilinear frames (handheld / webcam / video), and 360° equirectangular multi-tile inference.
"""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from app.storage import COCO_TO_TUT_ALIASES, DEFAULT_CATEGORY_COLORS, FALLBACK_PALETTE


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


class RealtimeDetector:
    """Thread-safe Ultralytics YOLO wrapper with checkpoint discovery and 360° tile mode."""

    BUILTIN_MODELS = ["yolo11n.pt", "yolo11s.pt"]

    def __init__(self, repo_root: str | Path, initial_model: Optional[str] = None) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.models_dir = self.repo_root / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._model = None
        self._active_model_id: str = ""
        self._class_names: Dict[int, str] = {}
        self._per_class_thresholds: Dict[str, float] = {}
        self._device: str = "cpu"

        discovered = self.discover_models()
        default_choice = initial_model
        if not default_choice:
            # Prefer a fine-tuned TUT Indoor best.pt if present; otherwise fast yolo11n.pt
            finetuned = [m["id"] for m in discovered if m["kind"] == "finetuned"]
            default_choice = finetuned[0] if finetuned else "yolo11n.pt"
        self._active_model_id = default_choice

    def discover_models(self) -> List[Dict[str, str]]:
        items: List[Dict[str, str]] = []
        seen = set()

        # 1. Fine-tuned runs under runs/indoor_detection/*/weights/best.pt
        runs_dir = self.repo_root / "runs" / "indoor_detection"
        if runs_dir.is_dir():
            for pt in sorted(runs_dir.glob("*/weights/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
                rel = str(pt.relative_to(self.repo_root))
                seen.add(rel)
                items.append({"id": rel, "label": f"Fine-Tuned: {pt.parent.parent.name} (best.pt)", "kind": "finetuned"})

        # 2. Custom weights placed in models/*.pt
        if self.models_dir.is_dir():
            for pt in sorted(self.models_dir.glob("*.pt")):
                rel = str(pt.relative_to(self.repo_root))
                if rel not in seen:
                    seen.add(rel)
                    items.append({"id": rel, "label": f"Custom: {pt.name}", "kind": "finetuned"})

        # 3. Built-in Ultralytics compact weights (auto-downloaded on first use)
        for bm in self.BUILTIN_MODELS:
            if bm not in seen:
                items.append({"id": bm, "label": f"Pretrained COCO: {bm}", "kind": "pretrained"})

        return items

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        self.load_model(self._active_model_id)

    def load_model(self, model_id: str) -> Dict[str, object]:
        import torch
        from ultralytics import YOLO

        candidate_path = self.repo_root / model_id
        load_target = str(candidate_path) if candidate_path.is_file() else model_id

        with self._lock:
            self._device = "0" if torch.cuda.is_available() else "cpu"
            model = YOLO(load_target)
            self._model = model
            self._active_model_id = model_id
            self._class_names = {int(k): str(v) for k, v in model.names.items()}
            self._per_class_thresholds = {}
            if candidate_path.is_file():
                thr_json = candidate_path.with_name("per_class_thresholds.json")
                if thr_json.is_file():
                    try:
                        self._per_class_thresholds = {
                            str(k).lower(): float(v)
                            for k, v in json.loads(thr_json.read_text(encoding="utf-8")).items()
                        }
                    except Exception:
                        self._per_class_thresholds = {}
            return self.status()

    def status(self) -> Dict[str, object]:
        return {
            "active_model": self._active_model_id,
            "loaded": self._model is not None,
            "device": self._device,
            "classes": list(self._class_names.values()),
            "per_class_thresholds": self._per_class_thresholds,
            "available_models": self.discover_models(),
        }

    def _color_for_label(self, label: str, class_id: int, category_colors: Optional[Dict[str, str]] = None) -> str:
        low = label.lower()
        if category_colors and low in category_colors:
            return category_colors[low]
        alias = COCO_TO_TUT_ALIASES.get(low)
        if alias and category_colors and alias in category_colors:
            return category_colors[alias]
        if low in DEFAULT_CATEGORY_COLORS:
            return DEFAULT_CATEGORY_COLORS[low]
        if alias and alias in DEFAULT_CATEGORY_COLORS:
            return DEFAULT_CATEGORY_COLORS[alias]
        return FALLBACK_PALETTE[class_id % len(FALLBACK_PALETTE)]

    def detect_bytes(
        self,
        image_bytes: bytes,
        conf: float = 0.30,
        iou: float = 0.55,
        imgsz: int = 640,
        mode: str = "rectilinear",
        category_colors: Optional[Dict[str, str]] = None,
    ) -> Dict[str, object]:
        with Image.open(io.BytesIO(image_bytes)) as im:
            rgb = im.convert("RGB")
        return self.detect_pil(
            rgb, conf=conf, iou=iou, imgsz=imgsz, mode=mode, category_colors=category_colors
        )

    def detect_pil(
        self,
        image: Image.Image,
        conf: float = 0.30,
        iou: float = 0.55,
        imgsz: int = 640,
        mode: str = "rectilinear",
        category_colors: Optional[Dict[str, str]] = None,
    ) -> Dict[str, object]:
        self._ensure_loaded()
        W, H = image.size
        t0 = time.perf_counter()

        # When calibrated per-class thresholds exist alongside best.pt, scale them around default 0.30 slider
        use_per_class = bool(self._per_class_thresholds)
        if use_per_class:
            scale_ratio = conf / 0.30
            effective_floor = max(0.05, min(t * scale_ratio for t in self._per_class_thresholds.values()))
        else:
            scale_ratio = 1.0
            effective_floor = conf

        with self._lock:
            if mode == "360_tiles":
                raw_dets = self._predict_360_tiles(image, conf=effective_floor, iou=iou, imgsz=imgsz)
            else:
                raw_dets = self._predict_single(image, conf=effective_floor, iou=iou, imgsz=imgsz)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        formatted = []
        for det in raw_dets:
            lbl = str(det["label"])
            sc = float(det["confidence"])
            if use_per_class:
                cls_thr = self._per_class_thresholds.get(lbl.lower(), 0.30) * scale_ratio
                if sc < min(max(cls_thr, 0.05), 0.95):
                    continue
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            cid = int(det["class_id"])
            formatted.append(
                {
                    "class_id": cid,
                    "label": lbl,
                    "confidence": round(float(det["confidence"]), 3),
                    "color": self._color_for_label(lbl, cid, category_colors),
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1),
                    "nx1": round(x1 / max(W, 1), 5),
                    "ny1": round(y1 / max(H, 1), 5),
                    "nx2": round(x2 / max(W, 1), 5),
                    "ny2": round(y2 / max(H, 1), 5),
                }
            )

        return {
            "model": self._active_model_id,
            "mode": mode,
            "width": W,
            "height": H,
            "inference_ms": elapsed_ms,
            "count": len(formatted),
            "detections": formatted,
        }

    def _predict_single(
        self, image: Image.Image, conf: float, iou: float, imgsz: int
    ) -> List[Dict[str, object]]:
        res = self._model.predict(
            image,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self._device,
            verbose=False,
        )[0]
        out: List[Dict[str, object]] = []
        if len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for coords, sc, cid in zip(xyxy, confs, clss):
                out.append(
                    {
                        "class_id": int(cid),
                        "label": self._class_names.get(int(cid), str(cid)),
                        "confidence": float(sc),
                        "x1": float(coords[0]),
                        "y1": float(coords[1]),
                        "x2": float(coords[2]),
                        "y2": float(coords[3]),
                    }
                )
        return out

    def _predict_360_tiles(
        self, image: Image.Image, conf: float, iou: float, imgsz: int
    ) -> List[Dict[str, object]]:
        """Slice an equirectangular 360° panorama into overlapping rectilinear-like windows
        (including across the ±180° horizontal wrap-around seam) and deduplicate via per-class NMS.
        """
        W, H = image.size
        arr = np.asarray(image)
        # Double horizontally to allow clean sliding windows across the right-to-left 360° seam
        wrapped = np.concatenate([arr, arr[:, : W // 2, :]], axis=1)

        tile_w = max(320, int(round(W * 0.34)))
        step_x = max(160, int(round(W / 5.0)))
        # Two overlapping vertical bands avoid severe top/bottom pole aspect distortion while covering ceiling exit signs + floor chairs
        y_bands: List[Tuple[int, int]] = [
            (int(round(H * 0.06)), int(round(H * 0.76))),
            (int(round(H * 0.24)), int(round(H * 0.94))),
        ]

        crops: List[Image.Image] = []
        offsets: List[Tuple[int, int]] = []
        for x0 in range(0, W, step_x):
            for y0, y1 in y_bands:
                patch = wrapped[y0:y1, x0 : x0 + tile_w, :]
                crops.append(Image.fromarray(patch))
                offsets.append((x0, y0))

        batch_results = self._model.predict(
            crops,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self._device,
            verbose=False,
        )

        candidates: List[Dict[str, object]] = []
        for res, (ox, oy) in zip(batch_results, offsets):
            if not len(res.boxes):
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for coords, sc, cid in zip(xyxy, confs, clss):
                gx1 = float(coords[0]) + ox
                gy1 = min(max(float(coords[1]) + oy, 0.0), float(H))
                gx2 = float(coords[2]) + ox
                gy2 = min(max(float(coords[3]) + oy, 0.0), float(H))
                # Wrap center modulo W back into primary [0, W] equirectangular domain
                cx = 0.5 * (gx1 + gx2)
                if cx >= W:
                    gx1 -= W
                    gx2 -= W
                gx1 = min(max(gx1, 0.0), float(W))
                gx2 = min(max(gx2, 0.0), float(W))
                if (gx2 - gx1) >= 4.0 and (gy2 - gy1) >= 4.0:
                    candidates.append(
                        {
                            "class_id": int(cid),
                            "label": self._class_names.get(int(cid), str(cid)),
                            "confidence": float(sc),
                            "x1": gx1,
                            "y1": gy1,
                            "x2": gx2,
                            "y2": gy2,
                        }
                    )

        # Greedy per-class NMS across merged panorama coordinates
        candidates.sort(key=lambda d: float(d["confidence"]), reverse=True)
        kept: List[Dict[str, object]] = []
        for cand in candidates:
            c_box = (float(cand["x1"]), float(cand["y1"]), float(cand["x2"]), float(cand["y2"]))
            duplicate = False
            for prev in kept:
                if prev["class_id"] != cand["class_id"]:
                    continue
                p_box = (float(prev["x1"]), float(prev["y1"]), float(prev["x2"]), float(prev["y2"]))
                if _box_iou(c_box, p_box) >= iou:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(cand)
        return kept
