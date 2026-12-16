"""FastAPI web server for tampered text detection in document images."""

from __future__ import annotations

from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from web.model import (
    CLASS_DESCRIPTIONS_VI,
    CLASS_NAMES,
    IMAGE_SIZE,
    TamperDetector,
    pil_to_data_uri,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = ROOT_DIR / "datasets" / "Minh-TFR" / "test_datas" / "imgs"
REAL_SAMPLE_PATH = (
    ROOT_DIR
    / "datasets"
    / "TFR"
    / "TFR_extracted"
    / "data"
    / "test_datas"
    / "DOC_AUTH_3500"
    / "imgs"
    / "USJPEG_170056.jpg"
)
CURATED_TAMPERED_SAMPLES = ["1108.jpg", "10.jpg", "10010.jpg", "13721.jpg"]
EXTRA_SAMPLES = {
    "real_test.jpg": REAL_SAMPLE_PATH,
}

_detector: TamperDetector | None = None


def get_detector() -> TamperDetector:
    """Return the singleton TamperDetector, loading it lazily if needed."""
    global _detector
    if _detector is None:
        _detector = TamperDetector()
    return _detector


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_detector()
    yield


app = FastAPI(
    title="LightweightDTD — Tampered Text Detection",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    """Report model readiness, device, checkpoint metadata, and class names."""
    detector = get_detector()
    return {
        "status": "ok",
        "device": detector.device,
        "checkpoint": detector.checkpoint_path.name,
        "image_size": list(IMAGE_SIZE),
        "classes": CLASS_NAMES,
        "checkpoint_meta": detector.checkpoint_meta,
    }


@app.get("/api/samples")
def list_samples() -> dict:
    """Return curated test images from TFR for one-click trying."""
    samples: list[dict[str, str]] = []
    if SAMPLES_DIR.exists():
        for name in CURATED_TAMPERED_SAMPLES:
            if (SAMPLES_DIR / name).is_file():
                samples.append({"name": name, "url": f"/api/samples/{name}"})

    for name, path in EXTRA_SAMPLES.items():
        if path.is_file():
            samples.append(
                {
                    "name": name,
                    "label": f"{name} (ảnh thật)",
                    "url": f"/api/samples/{name}",
                }
            )

    return {"samples": samples}


@app.get("/api/samples/{filename}")
def get_sample(filename: str) -> FileResponse:
    """Safely serve a sample image from the TFR test directory."""
    if filename in EXTRA_SAMPLES and EXTRA_SAMPLES[filename].is_file():
        return FileResponse(EXTRA_SAMPLES[filename])

    if not SAMPLES_DIR.exists():
        raise HTTPException(status_code=404, detail="Thư mục ảnh mẫu không tồn tại.")

    target = (SAMPLES_DIR / filename).resolve()
    samples_root = SAMPLES_DIR.resolve()
    if target.parent != samples_root or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy ảnh mẫu.")

    return FileResponse(target)


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
) -> dict:
    """Run tampered text detection on an uploaded document image."""
    if not (0.0 < threshold < 1.0):
        raise HTTPException(
            status_code=400,
            detail="Threshold phải nằm trong khoảng (0, 1).",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File tải lên bị rỗng.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            pil_image = img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Không thể đọc file ảnh. Hãy chọn ảnh PNG, JPG, WEBP hoặc BMP hợp lệ.",
        ) from exc

    detector = get_detector()
    start = time.perf_counter()
    result = detector.predict(pil_image, threshold=threshold, top_k=3)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    top3_set = {name for name, _ in result.top3_classes}
    sorted_classes = sorted(
        result.all_class_probs.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "filename": file.filename or "uploaded_image",
        "images": {
            "resized_input": pil_to_data_uri(result.resized_image),
            "overlay": pil_to_data_uri(result.overlay_image),
            "heatmap": pil_to_data_uri(result.heatmap_image),
            "binary_mask": pil_to_data_uri(result.mask_image),
        },
        "metrics": {
            "original_size": list(result.original_size),
            "processed_size": list(result.processed_size),
            "threshold": threshold,
            "tampered_pixels": result.tampered_pixels,
            "total_pixels": result.total_pixels,
            "tampered_area_pct": round(result.tampered_area_pct, 2),
            "inference_ms": round(elapsed_ms, 1),
        },
        "classification": {
            "all_classes": [
                {
                    "name": name,
                    "label_vi": CLASS_DESCRIPTIONS_VI[name],
                    "probability": round(score, 4),
                    "confidence_pct": round(score * 100.0, 2),
                    "is_top3": name in top3_set,
                    "is_active": score >= threshold,
                }
                for name, score in sorted_classes
            ],
            "top3_classes": [
                {
                    "name": name,
                    "label_vi": CLASS_DESCRIPTIONS_VI[name],
                    "confidence_pct": round(score * 100.0, 2),
                }
                for name, score in result.top3_classes
            ],
        },
    }
