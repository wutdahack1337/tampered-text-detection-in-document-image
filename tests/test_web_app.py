"""Integration and edge-case tests for the tampered text detection web app."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from web.app import SAMPLES_DIR, app
from web.model import CLASS_NAMES, IMAGE_SIZE


def _make_png_bytes(size: tuple[int, int], mode: str = "RGB") -> bytes:
    color = (220, 220, 220, 255) if mode == "RGBA" else (220, 220, 220) if mode == "RGB" else 200
    img = Image.new(mode, size, color=color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["checkpoint"] == "best_model_multi_label.pth"
    assert data["image_size"] == list(IMAGE_SIZE)
    assert data["classes"] == CLASS_NAMES


def test_predict_real_dataset_sample_and_large_rgba_image():
    with TestClient(app) as client:
        sample_files = sorted(SAMPLES_DIR.glob("*.jpg"))
        assert sample_files, "Expected sample images in datasets/Minh-TFR/test_datas/imgs"

        with open(sample_files[0], "rb") as f:
            resp = client.post(
                "/api/predict",
                files={"file": (sample_files[0].name, f, "image/jpeg")},
                data={"threshold": "0.5"},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["metrics"]["processed_size"] == [588, 588]
        assert body["metrics"]["total_pixels"] == 588 * 588
        assert set(body["images"].keys()) == {"resized_input", "overlay", "heatmap", "binary_mask"}
        for uri in body["images"].values():
            assert uri.startswith("data:image/png;base64,")
        assert len(body["classification"]["all_classes"]) == 6
        assert len(body["classification"]["top3_classes"]) == 3

        # Large RGBA image should be converted and resized to 588x588 cleanly.
        large_rgba = _make_png_bytes((1200, 900), mode="RGBA")
        resp_rgba = client.post(
            "/api/predict",
            files={"file": ("doc.png", large_rgba, "image/png")},
            data={"threshold": "0.4"},
        )
        assert resp_rgba.status_code == 200
        rgba_body = resp_rgba.json()
        assert rgba_body["metrics"]["original_size"] == [1200, 900]
        assert rgba_body["metrics"]["processed_size"] == [588, 588]


def test_predict_rejects_invalid_inputs_and_blocks_traversal():
    with TestClient(app) as client:
        resp_empty = client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")},
            data={"threshold": "0.5"},
        )
        assert resp_empty.status_code == 400

        resp_bad_img = client.post(
            "/api/predict",
            files={"file": ("not_an_img.png", b"not-image-bytes", "image/png")},
            data={"threshold": "0.5"},
        )
        assert resp_bad_img.status_code == 400

        resp_bad_thresh = client.post(
            "/api/predict",
            files={"file": ("ok.png", _make_png_bytes((100, 100)), "image/png")},
            data={"threshold": "1.2"},
        )
        assert resp_bad_thresh.status_code == 400

        resp_traversal = client.get("/api/samples/..%2F..%2Ftrain_datas.jsonl")
        assert resp_traversal.status_code == 404


def test_curated_samples_order_and_availability():
    with TestClient(app) as client:
        resp = client.get("/api/samples")
        assert resp.status_code == 200
        samples = resp.json()["samples"]
        names = [s["name"] for s in samples]
        assert names == ["1108.jpg", "10.jpg", "10010.jpg", "13721.jpg", "real_test.jpg"]
        assert samples[-1]["label"] == "real_test.jpg (ảnh thật)"

        for sample in samples:
            img_resp = client.get(sample["url"])
            assert img_resp.status_code == 200
            assert len(img_resp.content) > 0
