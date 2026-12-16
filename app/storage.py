"""SQLite-backed storage layer for dynamic categories, image assets, bounding-box annotations,
and Ultralytics YOLO / COCO JSON dataset exports.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sqlite3
import time
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.dataset_utils import CLASSES, locate_or_extract_dataset, parse_tut_dataset

DEFAULT_CATEGORY_COLORS: Dict[str, str] = {
    "fireextinguisher": "#ef4444",
    "chair": "#3b82f6",
    "exit": "#10b981",
    "clock": "#eab308",
    "trashbin": "#f97316",
    "screen": "#a855f7",
    "printer": "#06b6d4",
}

FALLBACK_PALETTE: List[str] = [
    "#ec4899",
    "#14b8a6",
    "#84cc16",
    "#f43f5e",
    "#6366f1",
    "#fb923c",
    "#22d3ee",
    "#a3e635",
    "#e879f9",
    "#38bdf8",
]

# Helpful alias map when using a base COCO checkpoint before fine-tuned TUT weights are loaded
COCO_TO_TUT_ALIASES: Dict[str, str] = {
    "tv": "screen",
    "tvmonitor": "screen",
    "laptop": "screen",
}


class LabellingStore:
    """Concurrent-safe SQLite (WAL) persistence for local + Cloudflare-shared labelling."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.images_dir = self.data_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "labelling.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS categories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    color TEXT NOT NULL,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS images (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'upload',
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'unlabeled',
                    notes TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS annotations (
                    id TEXT PRIMARY KEY,
                    image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                    category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'manual',
                    confidence REAL
                );

                CREATE INDEX IF NOT EXISTS idx_annotations_image ON annotations(image_id);
                CREATE INDEX IF NOT EXISTS idx_annotations_category ON annotations(category_id);
                """
            )

            count = conn.execute("SELECT COUNT(*) FROM categories").fetchone()[0]
            if count == 0:
                now = time.time()
                for idx, cls_name in enumerate(CLASSES):
                    conn.execute(
                        "INSERT INTO categories (name, color, sort_order, created_at) VALUES (?, ?, ?, ?)",
                        (cls_name, DEFAULT_CATEGORY_COLORS.get(cls_name, FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)]), idx, now),
                    )
            conn.commit()

    # ------------------------------------------------------------------
    # Categories CRUD
    # ------------------------------------------------------------------
    def list_categories(self) -> List[Dict[str, object]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.name, c.color, c.sort_order,
                       COUNT(a.id) AS annotation_count
                FROM categories c
                LEFT JOIN annotations a ON a.category_id = c.id
                GROUP BY c.id
                ORDER BY c.sort_order ASC, c.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def add_category(self, name: str, color: Optional[str] = None) -> Dict[str, object]:
        clean_name = re.sub(r"\s+", "_", name.strip())
        if not clean_name:
            raise ValueError("Category name cannot be empty.")

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, name, color, sort_order FROM categories WHERE LOWER(name) = LOWER(?)",
                (clean_name,),
            ).fetchone()
            if existing:
                raise ValueError(f"Category '{existing['name']}' already exists.")

            max_order_row = conn.execute("SELECT COALESCE(MAX(sort_order), -1) FROM categories").fetchone()
            next_order = int(max_order_row[0]) + 1
            chosen_color = (
                color.strip()
                if (color and re.match(r"^#[0-9a-fA-F]{6}$", color.strip()))
                else FALLBACK_PALETTE[next_order % len(FALLBACK_PALETTE)]
            )
            cur = conn.execute(
                "INSERT INTO categories (name, color, sort_order, created_at) VALUES (?, ?, ?, ?)",
                (clean_name, chosen_color, next_order, time.time()),
            )
            conn.commit()
            cat_id = cur.lastrowid
            return {
                "id": cat_id,
                "name": clean_name,
                "color": chosen_color,
                "sort_order": next_order,
                "annotation_count": 0,
            }

    def update_category(
        self, category_id: int, name: Optional[str] = None, color: Optional[str] = None
    ) -> Dict[str, object]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM categories WHERE id = ?", (category_id,)).fetchone()
            if not row:
                raise KeyError(f"Category {category_id} not found.")

            new_name = re.sub(r"\s+", "_", name.strip()) if name is not None else row["name"]
            if not new_name:
                raise ValueError("Category name cannot be empty.")

            dup = conn.execute(
                "SELECT id FROM categories WHERE LOWER(name) = LOWER(?) AND id != ?",
                (new_name, category_id),
            ).fetchone()
            if dup:
                raise ValueError(f"Category '{new_name}' already exists.")

            new_color = (
                color.strip()
                if (color and re.match(r"^#[0-9a-fA-F]{6}$", color.strip()))
                else row["color"]
            )
            conn.execute(
                "UPDATE categories SET name = ?, color = ? WHERE id = ?",
                (new_name, new_color, category_id),
            )
            conn.commit()

        cats = {c["id"]: c for c in self.list_categories()}
        return cats[category_id]

    def delete_category(self, category_id: int) -> None:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM categories WHERE id = ?", (category_id,))
            if cur.rowcount == 0:
                raise KeyError(f"Category {category_id} not found.")
            conn.commit()

    def resolve_or_create_category_for_label(
        self, raw_label: str, auto_create: bool = False
    ) -> Optional[Dict[str, object]]:
        cats = self.list_categories()
        by_lower = {str(c["name"]).lower(): c for c in cats}
        norm_key = re.sub(r"\s+", "_", raw_label.strip()).lower()
        if norm_key in by_lower:
            return by_lower[norm_key]
        aliased = COCO_TO_TUT_ALIASES.get(norm_key) or COCO_TO_TUT_ALIASES.get(raw_label.strip().lower())
        if aliased and aliased in by_lower:
            return by_lower[aliased]
        if auto_create and norm_key:
            return self.add_category(norm_key)
        return None

    # ------------------------------------------------------------------
    # Images & Annotations CRUD
    # ------------------------------------------------------------------
    def add_image_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        source: str = "upload",
        initial_boxes: Optional[List[Dict[str, object]]] = None,
        status: Optional[str] = None,
    ) -> Dict[str, object]:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
            width, height = rgb.size
            img_id = uuid.uuid4().hex[:12]
            safe_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(filename).stem)[:60] or "frame"
            stored_name = f"{img_id}_{safe_stem}.jpg"
            dest_path = self.images_dir / stored_name
            rgb.save(dest_path, format="JPEG", quality=93)

        now = time.time()
        init_status = status or ("draft" if initial_boxes else "unlabeled")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO images (id, filename, stored_path, source, width, height, status, notes, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, ?)
                """,
                (img_id, f"{safe_stem}.jpg", str(dest_path), source, width, height, init_status, now, now),
            )
            conn.commit()

        if initial_boxes:
            self.save_annotations(img_id, initial_boxes, status=init_status)

        return self.get_image(img_id)

    def import_tut_samples(
        self,
        repo_root: str | Path,
        limit: int = 24,
        include_ground_truth: bool = True,
    ) -> Dict[str, int]:
        """Import a stratified sample of frames from the local TUT Indoor dataset into the labeller."""
        dataset_root = locate_or_extract_dataset(repo_root)
        records, _ = parse_tut_dataset(dataset_root, clip_boxes=True)

        with self._connect() as conn:
            existing_names = {
                r["filename"] for r in conn.execute("SELECT filename FROM images WHERE source = 'tut_dataset'").fetchall()
            }

        cats_by_name = {str(c["name"]).lower(): int(c["id"]) for c in self.list_categories()}

        # Pick diverse frames covering rare classes first, then spread across sequences
        candidates = [r for r in records if r.filename not in existing_names]
        candidates.sort(
            key=lambda r: (
                "printer" in r.unique_classes,
                "screen" in r.unique_classes,
                len(r.unique_classes),
                -r.frame_num,
            ),
            reverse=True,
        )
        selected = candidates[: max(1, min(limit, 200))]

        imported = 0
        now = time.time()
        with self._connect() as conn:
            for rec in selected:
                src_p = Path(rec.filepath)
                if not src_p.is_file():
                    continue
                img_id = uuid.uuid4().hex[:12]
                dst_p = self.images_dir / f"{img_id}_{rec.filename}"
                shutil.copy2(src_p, dst_p)
                st = "verified" if (include_ground_truth and rec.boxes) else "unlabeled"
                conn.execute(
                    """
                    INSERT INTO images (id, filename, stored_path, source, width, height, status, notes, created_at, updated_at)
                    VALUES (?, ?, ?, 'tut_dataset', ?, ?, ?, ?, ?, ?)
                    """,
                    (img_id, rec.filename, str(dst_p), rec.width, rec.height, st, f"Sequence: {rec.sequence}", now, now),
                )
                if include_ground_truth:
                    for b in rec.boxes:
                        cid = cats_by_name.get(b.label.lower())
                        if cid is not None:
                            conn.execute(
                                """
                                INSERT INTO annotations (id, image_id, category_id, x1, y1, x2, y2, source, confidence)
                                VALUES (?, ?, ?, ?, ?, ?, ?, 'tut_gt', 1.0)
                                """,
                                (uuid.uuid4().hex[:12], img_id, cid, b.x1, b.y1, b.x2, b.y2),
                            )
                imported += 1
            conn.commit()

        return {"imported": imported, "skipped_existing": len(existing_names)}

    def list_images(self, status_filter: Optional[str] = None) -> List[Dict[str, object]]:
        with self._connect() as conn:
            query = """
                SELECT i.id, i.filename, i.source, i.width, i.height, i.status, i.notes,
                       i.created_at, i.updated_at, COUNT(a.id) AS box_count
                FROM images i
                LEFT JOIN annotations a ON a.image_id = i.id
            """
            params: List[object] = []
            if status_filter and status_filter != "all":
                query += " WHERE i.status = ?"
                params.append(status_filter)
            query += " GROUP BY i.id ORDER BY i.created_at DESC"
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def get_image(self, image_id: str) -> Dict[str, object]:
        with self._connect() as conn:
            img_row = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
            if not img_row:
                raise KeyError(f"Image '{image_id}' not found.")
            ann_rows = conn.execute(
                """
                SELECT a.id, a.category_id, c.name AS category_name, c.color AS category_color,
                       a.x1, a.y1, a.x2, a.y2, a.source, a.confidence
                FROM annotations a
                JOIN categories c ON c.id = a.category_id
                WHERE a.image_id = ?
                ORDER BY a.rowid ASC
                """,
                (image_id,),
            ).fetchall()
            result = dict(img_row)
            result["annotations"] = [dict(a) for a in ann_rows]
            return result

    def delete_image(self, image_id: str) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT stored_path FROM images WHERE id = ?", (image_id,)).fetchone()
            if not row:
                raise KeyError(f"Image '{image_id}' not found.")
            conn.execute("DELETE FROM images WHERE id = ?", (image_id,))
            conn.commit()
        p = Path(row["stored_path"])
        if p.is_file():
            p.unlink()

    def save_annotations(
        self,
        image_id: str,
        boxes: Sequence[Dict[str, object]],
        status: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, object]:
        with self._connect() as conn:
            img_row = conn.execute("SELECT width, height, status, notes FROM images WHERE id = ?", (image_id,)).fetchone()
            if not img_row:
                raise KeyError(f"Image '{image_id}' not found.")

            W, H = float(img_row["width"]), float(img_row["height"])
            valid_cats = {int(r["id"]) for r in conn.execute("SELECT id FROM categories").fetchall()}

            conn.execute("DELETE FROM annotations WHERE image_id = ?", (image_id,))
            kept = 0
            for b in boxes:
                cid = int(b["category_id"])
                if cid not in valid_cats:
                    raise ValueError(f"Unknown category_id: {cid}")
                x1 = min(max(float(b["x1"]), 0.0), W)
                y1 = min(max(float(b["y1"]), 0.0), H)
                x2 = min(max(float(b["x2"]), 0.0), W)
                y2 = min(max(float(b["y2"]), 0.0), H)
                if x2 < x1:
                    x1, x2 = x2, x1
                if y2 < y1:
                    y1, y2 = y2, y1
                if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
                    continue
                ann_id = str(b.get("id") or uuid.uuid4().hex[:12])
                src = str(b.get("source") or "manual")
                conf = float(b["confidence"]) if b.get("confidence") is not None else None
                conn.execute(
                    """
                    INSERT INTO annotations (id, image_id, category_id, x1, y1, x2, y2, source, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ann_id, image_id, cid, round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2), src, conf),
                )
                kept += 1

            new_status = status if status in {"unlabeled", "draft", "verified"} else (
                "draft" if kept > 0 and img_row["status"] == "unlabeled" else img_row["status"]
            )
            new_notes = notes if notes is not None else img_row["notes"]
            conn.execute(
                "UPDATE images SET status = ?, notes = ?, updated_at = ? WHERE id = ?",
                (new_status, new_notes, time.time(), image_id),
            )
            conn.commit()

        return self.get_image(image_id)

    # ------------------------------------------------------------------
    # Dataset Exports (Ultralytics YOLO ZIP & COCO JSON)
    # ------------------------------------------------------------------
    def export_coco_dict(self, only_verified: bool = False) -> Dict[str, object]:
        cats = self.list_categories()
        cat_id_to_contiguous = {int(c["id"]): idx + 1 for idx, c in enumerate(cats)}
        categories_json = [
            {"id": idx + 1, "name": c["name"], "color": c["color"], "supercategory": "indoor_object"}
            for idx, c in enumerate(cats)
        ]

        imgs = self.list_images("verified" if only_verified else None)
        images_json = []
        annotations_json = []
        ann_seq = 1
        for img_idx, item in enumerate(imgs, start=1):
            full = self.get_image(str(item["id"]))
            images_json.append(
                {
                    "id": img_idx,
                    "file_name": full["filename"],
                    "width": full["width"],
                    "height": full["height"],
                    "status": full["status"],
                }
            )
            for a in full["annotations"]:
                x1, y1, x2, y2 = float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"])
                bw, bh = x2 - x1, y2 - y1
                annotations_json.append(
                    {
                        "id": ann_seq,
                        "image_id": img_idx,
                        "category_id": cat_id_to_contiguous[int(a["category_id"])],
                        "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                ann_seq += 1

        return {
            "info": {"description": "Indoor Spatial Labelling Studio Export", "exported_at": time.time()},
            "categories": categories_json,
            "images": images_json,
            "annotations": annotations_json,
        }

    def export_yolo_zip_bytes(self, only_verified: bool = False) -> bytes:
        cats = self.list_categories()
        cat_id_to_yolo = {int(c["id"]): idx for idx, c in enumerate(cats)}
        imgs = self.list_images("verified" if only_verified else None)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            names_yaml = "\n".join(f"  {idx}: {c['name']}" for idx, c in enumerate(cats))
            zf.writestr(
                "dataset.yaml",
                f"# Exported from Indoor Spatial Labelling Studio\n"
                f"path: .\n"
                f"train: images/train\n"
                f"val: images/train\n"
                f"nc: {len(cats)}\n"
                f"names:\n{names_yaml}\n",
            )
            zf.writestr("classes.txt", "\n".join(str(c["name"]) for c in cats) + "\n")

            for item in imgs:
                full = self.get_image(str(item["id"]))
                src_path = Path(str(full["stored_path"]))
                if not src_path.is_file():
                    continue
                unique_stem = f"{full['id']}_{Path(str(full['filename'])).stem}"
                zf.write(src_path, arcname=f"images/train/{unique_stem}.jpg")

                W, H = float(full["width"]), float(full["height"])
                lines = []
                for a in full["annotations"]:
                    yid = cat_id_to_yolo[int(a["category_id"])]
                    x1, y1, x2, y2 = float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"])
                    cx = min(max(((x1 + x2) * 0.5) / W, 0.0), 1.0)
                    cy = min(max(((y1 + y2) * 0.5) / H, 0.0), 1.0)
                    bw = min(max((x2 - x1) / W, 0.0), 1.0)
                    bh = min(max((y2 - y1) / H, 0.0), 1.0)
                    lines.append(f"{yid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                zf.writestr(f"labels/train/{unique_stem}.txt", "\n".join(lines) + ("\n" if lines else ""))

        return buf.getvalue()
