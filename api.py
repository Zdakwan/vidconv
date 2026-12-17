from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.config import CLASS_NAMES, MODELS_DIR
from src.detector import ProductDetector, draw_overlay
from src.tracker import CentroidTracker, LineCounter

app = FastAPI(title="SI-RESIK Vision API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PRODUCER_MAP = {
    "Kapal_Api": "PT Santos Jaya Abadi",
    "Good_Day": "PT Santos Jaya Abadi",
    "Energen": "PT Mayora Indah Tbk",
    "Torabika": "PT Mayora Indah Tbk",
    "Kopi_Luwak": "PT Java Prima Abadi",
    "Luwak_White_Coffe": "PT Java Prima Abadi",
    "Maxtea": "PT Sari Incofood Corporation",
}
EXCLUDED_CLASSES = {"Indocafe"}
SACHET_WEIGHT_GRAM = 2.0

MODEL_PATH = MODELS_DIR / "best.pt"
if not MODEL_PATH.exists():
    onnx_path = MODELS_DIR / "best.onnx"
    if onnx_path.exists():
        MODEL_PATH = onnx_path

ACTIVE_CLASSES = [c for c in CLASS_NAMES if c not in EXCLUDED_CLASSES]
detector = ProductDetector(MODEL_PATH, list(CLASS_NAMES))
tracker = CentroidTracker()
counter = LineCounter(ACTIVE_CLASSES)


def encode_image_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": str(MODEL_PATH.name),
        "classes": ACTIVE_CLASSES,
        "producer_map": PRODUCER_MAP,
        "sachet_weight_gram": SACHET_WEIGHT_GRAM,
    }


@app.post("/api/reset")
def reset_state():
    tracker.reset()
    counter.reset()
    return {"status": "reset"}


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    confidence: float = Form(0.45),
    ood_threshold: float = Form(0.50),
    min_area: int = Form(1500),
    use_ood: bool = Form(True),
    line_position: int = Form(55),
    is_video: bool = Form(False),
):
    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"error": "Gambar tidak valid"}

    # Simpan threshold OOD tanpa BOM agar terbaca bersih oleh ood_guard
    Path("ood_thresh.txt").write_text(f"{ood_threshold:.2f}", encoding="utf-8")

    h, _ = frame.shape[:2]
    line_y = int(h * (line_position / 100.0))

    raw_detections, unknowns = detector.detect(
        frame,
        confidence_threshold=confidence,
        min_area=min_area,
        use_ood=use_ood,
        is_video=is_video,
    )

    # Filter Indocafe agar selaras dengan config terbaru & laporan EPR
    detections = [
        d for d in raw_detections
        if d.get("class_name") not in EXCLUDED_CLASSES
    ]

    tracks = tracker.update(detections) if is_video else []
    annotated = draw_overlay(frame.copy(), detections, tracks, line_y)

    counts: dict[str, int] = {}
    for d in detections:
        cls_name = str(d.get("class_name", "unknown"))
        counts[cls_name] = counts.get(cls_name, 0) + 1

    producer_totals: dict[str, int] = {}
    for brand, qty in counts.items():
        pt = PRODUCER_MAP.get(brand, "Produsen Lainnya")
        producer_totals[pt] = producer_totals.get(pt, 0) + qty

    total_known = sum(counts.values())
    total_weight_kg = (total_known * SACHET_WEIGHT_GRAM) / 1000.0

    return {
        "image_annotated": encode_image_b64(annotated),
        "detections": [
            {
                "class_name": d.get("class_name"),
                "produsen_fmcg": PRODUCER_MAP.get(d.get("class_name"), "Produsen Lainnya"),
                "confidence": round(float(d.get("confidence", 0.0)), 3),
                "ood_score": round(float(d["ood_score"]), 3) if d.get("ood_score") is not None else None,
                "bbox": d.get("bbox"),
                "area": int(d.get("area", 0)),
            }
            for d in detections
        ],
        "unknowns": [
            {
                "confidence": round(float(u.get("confidence", 0.0)), 3),
                "ood_score": round(float(u["ood_score"]), 3) if u.get("ood_score") is not None else None,
                "reason": u.get("reason", "-"),
                "area": int(u.get("area", 0)),
            }
            for u in unknowns
        ],
        "summary": {
            "total_known": total_known,
            "unknown_count": len(unknowns),
            "total_weight_kg": round(total_weight_kg, 4),
            "counts": counts,
            "producer_totals": producer_totals,
        },
    }