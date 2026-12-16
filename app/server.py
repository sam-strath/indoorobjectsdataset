"""FastAPI + WebSocket server for real-time indoor object detection (handheld, webcam, video, 360°)
and collaborative web-based bounding-box labelling (local & Cloudflare Tunnel ready).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.detector import RealtimeDetector
from app.storage import LabellingStore
from src.dataset_utils import locate_or_extract_dataset, parse_tut_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"


class CategoryCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    color: Optional[str] = None


class CategoryUpdateRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=64)
    color: Optional[str] = None


class BoxPayload(BaseModel):
    id: Optional[str] = None
    category_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    source: str = "manual"
    confidence: Optional[float] = None


class SaveAnnotationsRequest(BaseModel):
    boxes: List[BoxPayload]
    status: Optional[str] = None
    notes: Optional[str] = None


class AutoLabelRequest(BaseModel):
    conf: float = 0.25
    iou: float = 0.55
    imgsz: int = 640
    mode: str = "rectilinear"
    replace_existing: bool = False
    auto_create_categories: bool = False


class ImportTUTRequest(BaseModel):
    limit: int = 24
    include_ground_truth: bool = True


class ModelSelectRequest(BaseModel):
    model_id: str


def create_app(
    data_dir: Optional[str | Path] = None,
    initial_model: Optional[str] = None,
    access_token: Optional[str] = None,
) -> FastAPI:
    resolved_data_dir = Path(
        data_dir or os.environ.get("INDOOR_APP_DATA_DIR") or (REPO_ROOT / "app_data")
    ).resolve()
    configured_token = (
        access_token if access_token is not None else os.environ.get("APP_ACCESS_TOKEN", "").strip()
    )

    store = LabellingStore(resolved_data_dir)
    detector = RealtimeDetector(REPO_ROOT, initial_model=initial_model)

    # Lazy-cached local TUT walkthrough frames for instant live-stream demoing without a webcam
    tut_demo_cache: List[Path] = []

    def _get_tut_demo_frames() -> List[Path]:
        if not tut_demo_cache:
            try:
                droot = locate_or_extract_dataset(REPO_ROOT)
                recs, _ = parse_tut_dataset(droot, clip_boxes=True)
                # Sequence 3 & Sequence 2 continuous corridor walks make great live walkthrough streams
                tut_demo_cache.extend(Path(r.filepath) for r in recs if Path(r.filepath).is_file())
            except Exception:
                pass
        return tut_demo_cache

    def verify_auth(
        x_access_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
    ) -> None:
        if not configured_token:
            return
        supplied = (x_access_token or token or "").strip()
        if supplied != configured_token:
            raise HTTPException(status_code=401, detail="Invalid or missing access token.")

    app = FastAPI(
        title="Indoor Spatial Vision — Real-Time Detector & Collaborative Labeller",
        version="1.0.0",
    )
    app.state.store = store
    app.state.detector = detector

    # Allow Cloudflare domain & local browser origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _cat_color_map() -> Dict[str, str]:
        return {str(c["name"]).lower(): str(c["color"]) for c in store.list_categories()}

    # ------------------------------------------------------------------
    # Public / Bootstrap Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> Dict[str, object]:
        return {
            "status": "ok",
            "auth_required": bool(configured_token),
            "demo_frames_available": len(_get_tut_demo_frames()),
        }

    @app.get("/api/state", dependencies=[Depends(verify_auth)])
    def app_state() -> Dict[str, object]:
        return {
            "categories": store.list_categories(),
            "detector": detector.status(),
            "image_count": len(store.list_images()),
            "demo_frames_count": len(_get_tut_demo_frames()),
        }

    # ------------------------------------------------------------------
    # Model Management & Real-Time Inference Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/models", dependencies=[Depends(verify_auth)])
    def get_models() -> Dict[str, object]:
        return detector.status()

    @app.post("/api/models/select", dependencies=[Depends(verify_auth)])
    async def select_model(req: ModelSelectRequest) -> Dict[str, object]:
        try:
            return await asyncio.to_thread(detector.load_model, req.model_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to load model '{req.model_id}': {exc}") from exc

    @app.post("/api/detect", dependencies=[Depends(verify_auth)])
    async def detect_single(
        file: UploadFile = File(...),
        conf: float = Form(0.30),
        iou: float = Form(0.55),
        imgsz: int = Form(640),
        mode: str = Form("rectilinear"),
    ) -> Dict[str, object]:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty image payload.")
        colors = _cat_color_map()
        return await asyncio.to_thread(
            detector.detect_bytes,
            raw,
            conf=min(max(conf, 0.01), 0.99),
            iou=min(max(iou, 0.10), 0.95),
            imgsz=int(imgsz),
            mode=mode,
            category_colors=colors,
        )

    @app.get("/api/demo-frame/{frame_idx}", dependencies=[Depends(verify_auth)])
    def get_demo_frame(frame_idx: int) -> FileResponse:
        frames = _get_tut_demo_frames()
        if not frames:
            raise HTTPException(status_code=404, detail="Local TUT Indoor dataset frames not found.")
        chosen = frames[frame_idx % len(frames)]
        return FileResponse(chosen, media_type="image/jpeg")

    @app.websocket("/ws/detect")
    async def ws_detect(websocket: WebSocket) -> None:
        if configured_token:
            tok = (websocket.query_params.get("token") or "").strip()
            if tok != configured_token:
                await websocket.close(code=4401)
                return

        await websocket.accept()
        cfg = {
            "conf": 0.30,
            "iou": 0.55,
            "imgsz": 640,
            "mode": "rectilinear",
        }
        colors = _cat_color_map()
        last_color_refresh = 0.0

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break

                if msg.get("text") is not None:
                    try:
                        payload = json.loads(msg["text"])
                        if payload.get("type") == "config":
                            cfg["conf"] = min(max(float(payload.get("conf", cfg["conf"])), 0.01), 0.99)
                            cfg["iou"] = min(max(float(payload.get("iou", cfg["iou"])), 0.10), 0.95)
                            cfg["imgsz"] = int(payload.get("imgsz", cfg["imgsz"]))
                            cfg["mode"] = str(payload.get("mode", cfg["mode"]))
                            colors = _cat_color_map()
                            await websocket.send_json({"type": "config_ack", "config": cfg})
                    except Exception as exc:
                        await websocket.send_json({"type": "error", "detail": str(exc)})

                elif msg.get("bytes") is not None:
                    raw_jpeg = msg["bytes"]
                    now = asyncio.get_running_loop().time()
                    if now - last_color_refresh > 5.0:
                        colors = _cat_color_map()
                        last_color_refresh = now

                    result = await asyncio.to_thread(
                        detector.detect_bytes,
                        raw_jpeg,
                        conf=float(cfg["conf"]),
                        iou=float(cfg["iou"]),
                        imgsz=int(cfg["imgsz"]),
                        mode=str(cfg["mode"]),
                        category_colors=colors,
                    )
                    result["type"] = "detections"
                    await websocket.send_json(result)
        except WebSocketDisconnect:
            return

    # ------------------------------------------------------------------
    # Dynamic Category Management Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/categories", dependencies=[Depends(verify_auth)])
    def list_categories() -> List[Dict[str, object]]:
        return store.list_categories()

    @app.post("/api/categories", dependencies=[Depends(verify_auth)])
    def create_category(req: CategoryCreateRequest) -> Dict[str, object]:
        try:
            return store.add_category(req.name, req.color)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/categories/{category_id}", dependencies=[Depends(verify_auth)])
    def patch_category(category_id: int, req: CategoryUpdateRequest) -> Dict[str, object]:
        try:
            return store.update_category(category_id, name=req.name, color=req.color)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/categories/{category_id}", dependencies=[Depends(verify_auth)])
    def remove_category(category_id: int) -> Dict[str, str]:
        try:
            store.delete_category(category_id)
            return {"status": "deleted"}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Labelling Studio Image & Annotation Endpoints
    # ------------------------------------------------------------------
    @app.get("/api/images", dependencies=[Depends(verify_auth)])
    def list_images(status: Optional[str] = Query(default=None)) -> List[Dict[str, object]]:
        return store.list_images(status_filter=status)

    @app.post("/api/images/upload", dependencies=[Depends(verify_auth)])
    async def upload_images(files: List[UploadFile] = File(...)) -> Dict[str, object]:
        added = []
        for f in files:
            raw = await f.read()
            if not raw:
                continue
            item = await asyncio.to_thread(
                store.add_image_bytes, raw, filename=f.filename or "upload.jpg", source="upload"
            )
            added.append(item)
        return {"uploaded": len(added), "images": added}

    @app.post("/api/images/capture", dependencies=[Depends(verify_auth)])
    async def capture_live_frame(
        file: UploadFile = File(...),
        detections_json: str = Form("[]"),
        auto_create_categories: bool = Form(True),
    ) -> Dict[str, object]:
        """Save a frame directly from the Live Real-Time Stream into the Labelling Studio with its AI boxes."""
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Empty frame.")

        parsed_dets = json.loads(detections_json) if detections_json else []
        init_boxes = []
        for d in parsed_dets:
            lbl = str(d.get("label", "")).strip()
            cat = store.resolve_or_create_category_for_label(lbl, auto_create=auto_create_categories)
            if cat is not None:
                init_boxes.append(
                    {
                        "category_id": int(cat["id"]),
                        "x1": float(d["x1"]),
                        "y1": float(d["y1"]),
                        "x2": float(d["x2"]),
                        "y2": float(d["y2"]),
                        "source": "ai_live",
                        "confidence": float(d.get("confidence", 0.0)),
                    }
                )

        return await asyncio.to_thread(
            store.add_image_bytes,
            raw,
            filename=file.filename or "live_capture.jpg",
            source="live_capture",
            initial_boxes=init_boxes,
            status="draft" if init_boxes else "unlabeled",
        )

    @app.post("/api/images/import-tut", dependencies=[Depends(verify_auth)])
    async def import_tut(req: ImportTUTRequest) -> Dict[str, int]:
        try:
            return await asyncio.to_thread(
                store.import_tut_samples,
                REPO_ROOT,
                limit=req.limit,
                include_ground_truth=req.include_ground_truth,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/images/{image_id}", dependencies=[Depends(verify_auth)])
    def get_image_detail(image_id: str) -> Dict[str, object]:
        try:
            return store.get_image(image_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/images/{image_id}/file", dependencies=[Depends(verify_auth)])
    def get_image_file(image_id: str) -> FileResponse:
        try:
            info = store.get_image(image_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        p = Path(str(info["stored_path"]))
        if not p.is_file():
            raise HTTPException(status_code=404, detail="Image file missing on disk.")
        return FileResponse(p, media_type="image/jpeg")

    @app.delete("/api/images/{image_id}", dependencies=[Depends(verify_auth)])
    def delete_image(image_id: str) -> Dict[str, str]:
        try:
            store.delete_image(image_id)
            return {"status": "deleted"}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.put("/api/images/{image_id}/annotations", dependencies=[Depends(verify_auth)])
    def put_annotations(image_id: str, req: SaveAnnotationsRequest) -> Dict[str, object]:
        try:
            return store.save_annotations(
                image_id,
                [b.model_dump() for b in req.boxes],
                status=req.status,
                notes=req.notes,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/images/{image_id}/auto-label", dependencies=[Depends(verify_auth)])
    async def auto_label_image(image_id: str, req: AutoLabelRequest) -> Dict[str, object]:
        """Adhikari et al. (arXiv:1807.03142) Stage-2 model-assisted bounding box proposal generator."""
        try:
            img_info = store.get_image(image_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        img_path = Path(str(img_info["stored_path"]))
        raw_bytes = img_path.read_bytes()
        det_res = await asyncio.to_thread(
            detector.detect_bytes,
            raw_bytes,
            conf=req.conf,
            iou=req.iou,
            imgsz=req.imgsz,
            mode=req.mode,
            category_colors=_cat_color_map(),
        )

        existing_boxes = [] if req.replace_existing else [
            {
                "id": a["id"],
                "category_id": a["category_id"],
                "x1": a["x1"],
                "y1": a["y1"],
                "x2": a["x2"],
                "y2": a["y2"],
                "source": a["source"],
                "confidence": a["confidence"],
            }
            for a in img_info["annotations"]
        ]

        added_proposals = 0
        for d in det_res["detections"]:
            cat = store.resolve_or_create_category_for_label(
                str(d["label"]), auto_create=req.auto_create_categories
            )
            if cat is None:
                continue
            existing_boxes.append(
                {
                    "category_id": int(cat["id"]),
                    "x1": float(d["x1"]),
                    "y1": float(d["y1"]),
                    "x2": float(d["x2"]),
                    "y2": float(d["y2"]),
                    "source": "ai_proposal",
                    "confidence": float(d["confidence"]),
                }
            )
            added_proposals += 1

        updated = store.save_annotations(
            image_id,
            existing_boxes,
            status="draft" if (existing_boxes and img_info["status"] == "unlabeled") else img_info["status"],
        )
        updated["proposals_added"] = added_proposals
        updated["inference_ms"] = det_res["inference_ms"]
        return updated

    # ------------------------------------------------------------------
    # Dataset Export Endpoints (Ultralytics YOLO ZIP & COCO JSON)
    # ------------------------------------------------------------------
    @app.get("/api/export/yolo.zip", dependencies=[Depends(verify_auth)])
    async def export_yolo_zip(only_verified: bool = Query(default=False)) -> Response:
        zip_bytes = await asyncio.to_thread(store.export_yolo_zip_bytes, only_verified=only_verified)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="indoor_labelled_yolo_dataset.zip"'},
        )

    @app.get("/api/export/coco.json", dependencies=[Depends(verify_auth)])
    async def export_coco(only_verified: bool = Query(default=False)) -> JSONResponse:
        coco_dict = await asyncio.to_thread(store.export_coco_dict, only_verified=only_verified)
        return JSONResponse(
            content=coco_dict,
            headers={"Content-Disposition": 'attachment; filename="indoor_labelled_coco.json"'},
        )

    # Mount frontend SPA
    if STATIC_DIR.is_dir():
        app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return app


app = create_app()
