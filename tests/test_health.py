from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_returns_ok_and_model_details(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers.get("X-Request-ID")
    assert response.headers.get("Cache-Control") == "no-store"

    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["service"] == "camvid-segmentation-api"
    assert body["version"] == "1.0.0"
    assert isinstance(body["uptime_s"], (int, float))
    assert body["uptime_s"] >= 0
    assert body["timestamp"].endswith("Z")

    model = body["model"]
    assert model["loaded"] is True
    assert model["version"] == "fpn-mobilenetv2-camvid-1.0.0"
    assert model["architecture"] == "FPN"
    assert model["input_width"] == 480
    assert model["input_height"] == 352
    assert model["default_variant"] == "fp32"

    variants = {item["name"]: item for item in model["variants"]}
    assert set(variants) == {"fp32", "int8"}
    assert variants["fp32"]["available"] is True
    assert variants["int8"]["available"] is True
    assert variants["fp32"]["size_mb"] > 15
    assert len(variants["fp32"]["sha256"]) == 64

    runtime = body["runtime"]
    assert runtime["onnxruntime"]
    assert "CPUExecutionProvider" in runtime["providers"]


def test_api_info_contains_classes_limits_and_sources(client: TestClient) -> None:
    response = client.get("/api/info")
    assert response.status_code == 200
    body = response.json()

    assert body["model"]["loaded"] is True
    classes = body["classes"]
    assert len(classes) == 11
    assert [item["id"] for item in classes] == list(range(11))
    by_id = {item["id"]: item for item in classes}
    assert by_id[0]["name_ru"] == "Небо"
    assert by_id[3]["name_ru"] == "Дорога"
    assert by_id[10]["name_ru"] == "Велосипедист"
    assert all(item["color"].startswith("#") and len(item["color"]) == 7 for item in classes)

    limits = body["limits"]
    assert limits["max_upload_mb"] == 10.0
    assert limits["max_image_pixels"] == 16_000_000
    assert limits["allowed_formats"] == ["JPEG", "PNG", "WEBP", "BMP"]

    metrics = body["metrics"]
    assert metrics["miou"] == 64.42
    assert metrics["pixel_accuracy"] == 90.86
    assert isinstance(metrics["split"], str)

    assert len(body["sources"]) >= 3
    assert all(source["url"].startswith("https://") for source in body["sources"])


def test_frontend_and_static_assets_are_served(client: TestClient) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert root.headers["content-type"].startswith("text/html")
    assert "RoadSeg" in root.text
    assert "Content-Security-Policy" in root.headers
    assert "script-src 'self'" in root.headers["Content-Security-Policy"]
    assert "onclick=" not in root.text

    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert "/predict" in script.text

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert "text/css" in styles.headers["content-type"]

    icon = client.get("/favicon.svg")
    assert icon.status_code == 200
    assert "image/svg+xml" in icon.headers["content-type"]


def test_unknown_route_returns_structured_404(client: TestClient) -> None:
    response = client.get("/no-such-endpoint-xyz")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "NOT_FOUND"
    assert "не найден" in body["error"]["message"]
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]


def test_method_not_allowed_returns_structured_405(client: TestClient) -> None:
    response = client.get("/predict")
    assert response.status_code == 405
    body = response.json()
    assert body["error"]["code"] == "METHOD_NOT_ALLOWED"
    assert response.headers.get("allow") == "POST"
