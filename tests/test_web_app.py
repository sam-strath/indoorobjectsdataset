"""End-to-end integration tests for the real-time object detection WebSocket server,
dynamic category management, collaborative labelling studio, exports, and Cloudflare token auth.
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.server import create_app
from src.dataset_utils import locate_or_extract_dataset


class TestIndoorWebApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_root = locate_or_extract_dataset(REPO_ROOT)
        # Pick a real chair frame from sequence_1 so COCO pretrained yolo11n detects real chairs
        cls.sample_chair_jpg = (cls.dataset_root / "sequence_1" / "frame_s1_101.jpg").read_bytes()

    def test_categories_crud_annotations_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(data_dir=tmpdir)
            client = TestClient(app)

            # 1. Serve frontend HTML
            r_html = client.get("/")
            self.assertEqual(r_html.status_code, 200)
            self.assertIn("Indoor Spatial Vision", r_html.text)

            # 2. Verify 7 default TUT categories + add custom Matterport categories
            cats = client.get("/api/categories").json()
            self.assertEqual(len(cats), 7)

            r_new = client.post(
                "/api/categories",
                json={"name": "fireextinguisher_sign", "color": "#ff3366"},
            )
            self.assertEqual(r_new.status_code, 200)
            new_cat = r_new.json()
            self.assertEqual(new_cat["name"], "fireextinguisher_sign")
            self.assertEqual(new_cat["color"], "#ff3366")

            # Duplicate category should return 400
            r_dup = client.post("/api/categories", json={"name": "FIREEXTINGUISHER_SIGN"})
            self.assertEqual(r_dup.status_code, 400)

            # 3. Upload image & save manual + custom-category bounding boxes
            r_up = client.post(
                "/api/images/upload",
                files=[("files", ("frame_s1_101.jpg", self.sample_chair_jpg, "image/jpeg"))],
            )
            self.assertEqual(r_up.status_code, 200)
            img_id = r_up.json()["images"][0]["id"]

            r_save = client.put(
                f"/api/images/{img_id}/annotations",
                json={
                    "status": "verified",
                    "boxes": [
                        {"category_id": cats[1]["id"], "x1": 140, "y1": 90, "x2": 374, "y2": 465},
                        {"category_id": new_cat["id"], "x1": 580, "y1": 115, "x2": 815, "y2": 417},
                    ],
                },
            )
            self.assertEqual(r_save.status_code, 200)
            saved = r_save.json()
            self.assertEqual(saved["status"], "verified")
            self.assertEqual(len(saved["annotations"]), 2)

            # 4. Export YOLO ZIP & verify custom category is present in dataset.yaml & labels
            r_zip = client.get("/api/export/yolo.zip?only_verified=true")
            self.assertEqual(r_zip.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
                names = zf.namelist()
                self.assertIn("dataset.yaml", names)
                yaml_txt = zf.read("dataset.yaml").decode("utf-8")
                self.assertIn("fireextinguisher_sign", yaml_txt)
                self.assertIn("nc: 8", yaml_txt)
                lbl_files = [n for n in names if n.startswith("labels/train/") and n.endswith(".txt")]
                self.assertEqual(len(lbl_files), 1)
                lbl_lines = zf.read(lbl_files[0]).decode("utf-8").strip().splitlines()
                self.assertEqual(len(lbl_lines), 2)

            # 5. Export COCO JSON
            r_coco = client.get("/api/export/coco.json")
            self.assertEqual(r_coco.status_code, 200)
            coco = r_coco.json()
            self.assertEqual(len(coco["categories"]), 8)
            self.assertEqual(len(coco["annotations"]), 2)

    def test_realtime_websocket_detection_and_autolabel(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(data_dir=tmpdir, initial_model="yolo11n.pt")
            client = TestClient(app)

            # 1. Real-Time WebSocket Binary Frame Streaming
            with client.websocket_connect("/ws/detect") as ws:
                ws.send_text(json.dumps({"type": "config", "conf": 0.25, "iou": 0.55, "imgsz": 480, "mode": "rectilinear"}))
                ack = ws.receive_json()
                self.assertEqual(ack["type"], "config_ack")

                ws.send_bytes(self.sample_chair_jpg)
                det_msg = ws.receive_json()
                self.assertEqual(det_msg["type"], "detections")
                self.assertEqual(det_msg["width"], 1280)
                self.assertEqual(det_msg["height"], 720)
                self.assertGreaterEqual(det_msg["count"], 1)
                labels = {d["label"] for d in det_msg["detections"]}
                self.assertIn("chair", labels)

            # 2. Live Capture -> Labeller + Stage-2 AI Auto-Propose
            r_cap = client.post(
                "/api/images/capture",
                files={"file": ("live.jpg", self.sample_chair_jpg, "image/jpeg")},
                data={"detections_json": json.dumps(det_msg["detections"]), "auto_create_categories": "true"},
            )
            self.assertEqual(r_cap.status_code, 200)
            cap_img = r_cap.json()
            self.assertGreaterEqual(len(cap_img["annotations"]), 1)

            r_auto = client.post(
                f"/api/images/{cap_img['id']}/auto-label",
                json={"conf": 0.25, "iou": 0.55, "imgsz": 480, "replace_existing": True},
            )
            self.assertEqual(r_auto.status_code, 200)
            self.assertGreaterEqual(r_auto.json()["proposals_added"], 1)

    def test_cloudflare_access_token_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            app = create_app(data_dir=tmpdir, access_token="cf-secret-token")
            client = TestClient(app)

            self.assertTrue(client.get("/api/health").json()["auth_required"])
            self.assertEqual(client.get("/api/categories").status_code, 401)
            self.assertEqual(
                client.get("/api/categories", headers={"X-Access-Token": "cf-secret-token"}).status_code,
                200,
            )


if __name__ == "__main__":
    unittest.main()
