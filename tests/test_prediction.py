from __future__ import annotations

import base64
import io
import math
import statistics
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.conftest import make_image_bytes


def _decode_data_url(data_url: str) -> Image.Image:
    assert data_url.startswith("data:image/png;base64,")
    raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    image = Image.open(io.BytesIO(raw))
    image.load()
    return image


def test_prediction_response_contract(prediction) -> None:
    assert prediction.status_code == 200
    assert prediction.headers["content-type"].startswith("application/json")
    assert prediction.headers["Cache-Control"] == "no-store"
    request_id = prediction.headers["X-Request-ID"]
    assert len(request_id) == 32

    data = prediction.json()
    assert set(data) == {"request_id", "model", "timings_ms", "input", "result"}
    assert data["request_id"] == request_id

    model = data["model"]
    assert model["version"] == "fpn-mobilenetv2-camvid-1.0.0"
    assert model["variant"] == "fp32"
    assert model["precision"] == "FP32"
    assert model["format"] == "ONNX"
    assert model["opset"] == 17
    assert model["input_width"] == 480
    assert model["input_height"] == 352
    assert len(model["sha256"]) == 64
    assert model["size_mb"] > 17
    assert model["runtime"]["name"] == "onnxruntime"
    assert model["runtime"]["provider"] == "CPUExecutionProvider"
    assert model["runtime"]["version"]

    timings = data["timings_ms"]
    assert set(timings) == {"preprocess_ms", "inference_ms", "postprocess_ms", "total_ms"}
    assert all(value >= 0 for value in timings.values())
    assert timings["inference_ms"] > 0
    assert timings["total_ms"] >= timings["inference_ms"]
    assert timings["total_ms"] >= timings["preprocess_ms"]

    inp = data["input"]
    assert inp["width"] == 480
    assert inp["height"] == 360
    assert inp["format"] == "PNG"
    assert inp["bytes"] > 0
    assert inp["analyzed_width"] == 480
    assert inp["analyzed_height"] == 352
    assert inp["resized_width"] == 480
    assert inp["resized_height"] == 360
    assert inp["resize_scale"] == 1.0
    assert inp["crop_left"] == 0
    assert inp["crop_top"] == 4

    result = data["result"]
    assert result["task"] == "semantic_segmentation"
    classes = result["classes"]
    assert len(classes) == 11
    assert sum(item["pixel_count"] for item in classes) == 352 * 480
    assert abs(sum(item["share_percent"] for item in classes) - 100.0) <= 0.15
    shares = [item["share_percent"] for item in classes]
    assert shares == sorted(shares, reverse=True)
    assert result["dominant_class"]["id"] == classes[0]["id"]
    assert 1 <= len(result["top_classes"]) <= 3
    assert all(item["pixel_count"] > 0 for item in result["top_classes"])
    assert result["top_classes"][0]["id"] == result["dominant_class"]["id"]

    for item in classes:
        assert 0 <= item["share_percent"] <= 100
        assert 0 <= item["mean_confidence_percent"] <= 100
        low, high = item["share_ci95_percent"]
        assert 0 <= low <= high <= 100
        assert low - 0.01 <= item["share_percent"] <= high + 0.01
        assert item["color"].startswith("#") and len(item["color"]) == 7
        if item["pixel_count"] == 0:
            assert item["share_percent"] == 0
            assert item["mean_confidence_percent"] == 0
            assert item["share_ci95_percent"] == [0.0, 0.0]

    assert isinstance(result["bboxes"], list)
    for box in result["bboxes"]:
        assert box["width"] > 0 and box["height"] > 0
        assert box["x"] >= 0 and box["y"] >= 0
        assert box["x"] + box["width"] <= inp["width"]
        assert box["y"] + box["height"] <= inp["height"]
        assert 0 <= box["x_norm"] <= 1 and 0 <= box["y_norm"] <= 1
        assert box["area_percent"] > 0

    masks = result["masks"]
    assert masks["width"] == 480 and masks["height"] == 360
    assert masks["boxes_drawn"] == bool(result["bboxes"]) and len(result["bboxes"]) > 0
    mask_image = _decode_data_url(masks["mask_data_url"])
    overlay_image = _decode_data_url(masks["overlay_data_url"])
    assert mask_image.size == (480, 360)
    assert overlay_image.size == (480, 360)
    assert mask_image.mode == "RGB"
    assert overlay_image.mode == "RGB"

    assert len(result["recommendations"]) >= 2
    assert all(isinstance(text, str) and len(text) > 20 for text in result["recommendations"])
    assert len(result["sources"]) >= 3
    for source in result["sources"]:
        assert source["title"]
        assert source["url"].startswith("https://")


def test_alpha_min_area_and_boxes_parameters_are_applied(client: TestClient, sample_image_bytes: bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
        data={
            "model_variant": "fp32",
            "overlay_alpha": "0.25",
            "min_area_percent": "100",
            "draw_boxes": "false",
        },
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["result"]["bboxes"] == []
    assert data["result"]["masks"]["boxes_drawn"] is False
    assert data["result"]["masks"]["overlay_data_url"].startswith("data:image/png;base64,")


def test_int8_variant_is_available_and_returns_result(client: TestClient, sample_image_bytes: bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
        data={"model_variant": "int8"},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["model"]["variant"] == "int8"
    assert "INT8" in data["model"]["precision"]
    assert data["model"]["size_mb"] < 6
    assert data["timings_ms"]["total_ms"] < 5000
    assert len(data["result"]["classes"]) == 11


def test_rgba_and_grayscale_inputs_are_accepted(client: TestClient) -> None:
    rgba = make_image_bytes(480, 360, "PNG", mode="RGBA")
    response = client.post("/predict", files={"file": ("alpha.png", rgba, "image/png")})
    assert response.status_code == 200, response.text
    assert response.json()["input"]["format"] == "PNG"

    gray = make_image_bytes(480, 360, "JPEG", mode="L")
    response = client.post("/predict", files={"file": ("gray.jpg", gray, "image/jpeg")})
    assert response.status_code == 200, response.text
    assert response.json()["input"]["format"] == "JPEG"


def test_p95_latency_under_two_seconds(client: TestClient, sample_image_bytes: bytes) -> None:
    payload = {"file": ("scene.png", sample_image_bytes, "image/png")}

    for _ in range(2):
        warm = client.post("/predict", files=payload)
        assert warm.status_code == 200

    durations_ms: list[float] = []
    for _ in range(9):
        started = time.perf_counter()
        response = client.post("/predict", files=payload)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        assert response.status_code == 200
        durations_ms.append(elapsed_ms)
        server_total = response.json()["timings_ms"]["total_ms"]
        assert server_total <= elapsed_ms + 50

    ordered = sorted(durations_ms)
    p95_index = math.ceil(0.95 * len(ordered)) - 1
    p95_ms = ordered[max(0, p95_index)]
    p50_ms = statistics.median(durations_ms)
    assert p50_ms < 1500, f"p50={p50_ms:.1f} ms"
    assert p95_ms < 2000, f"p95={p95_ms:.1f} ms, все замеры: {durations_ms}"
