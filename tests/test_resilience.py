from __future__ import annotations

import logging

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.conftest import ROOT, make_image_bytes


def test_degraded_mode_when_model_directory_is_empty(tmp_path) -> None:
    application = create_app(Settings(model_dir=tmp_path, ort_intra_op_threads=1))
    with TestClient(application, raise_server_exceptions=False) as degraded_client:
        health = degraded_client.get("/health")
        assert health.status_code == 503
        body = health.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False
        assert body["model"]["loaded"] is False
        assert all(item["available"] is False for item in body["model"]["variants"])

        info = degraded_client.get("/api/info")
        assert info.status_code == 200
        assert info.json()["model"]["loaded"] is False

        response = degraded_client.post(
            "/predict",
            files={"file": ("scene.png", make_image_bytes(480, 360, "PNG"), "image/png")},
        )
        assert response.status_code == 503
        error = response.json()["error"]
        assert error["code"] == "MODEL_UNAVAILABLE"
        assert "MODEL_DIR" in error["message"]
        assert error["request_id"] == response.headers["X-Request-ID"]

        assert degraded_client.get("/health").status_code == 503


def test_unexpected_inference_error_returns_500_and_service_survives(monkeypatch) -> None:
    application = create_app(Settings(model_dir=ROOT / "models", ort_intra_op_threads=1))
    with TestClient(application, raise_server_exceptions=False) as resilient_client:
        segmenter = resilient_client.app.state.segmenter
        assert segmenter is not None and segmenter.loaded

        def boom(*args, **kwargs):
            raise RuntimeError("simulated inference crash")

        monkeypatch.setattr(segmenter, "predict", boom, raising=False)

        response = resilient_client.post(
            "/predict",
            files={"file": ("scene.png", make_image_bytes(480, 360, "PNG"), "image/png")},
        )
        assert response.status_code == 500
        payload = response.json()
        assert payload["error"]["code"] == "INTERNAL_ERROR"
        assert "simulated" not in response.text
        assert "Traceback" not in response.text
        assert payload["error"]["request_id"] == response.headers["X-Request-ID"]

        assert resilient_client.get("/health").status_code == 200


def test_bad_requests_do_not_degrade_service(client: TestClient) -> None:
    for _ in range(5):
        assert client.post("/predict").status_code == 422
        corrupt = client.post("/predict", files={"file": ("x.png", b"broken", "image/png")})
        assert corrupt.status_code == 422
    assert client.get("/health").status_code == 200


def test_request_ids_are_generated_and_not_taken_from_client(client: TestClient, sample_image_bytes: bytes) -> None:
    first = client.get("/health", headers={"X-Request-ID": "client-controlled-id"})
    second = client.get("/health")
    assert first.headers["X-Request-ID"] != "client-controlled-id"
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]
    assert len(first.headers["X-Request-ID"]) == 32

    response = client.post(
        "/predict",
        headers={"X-Request-ID": "client-controlled-id"},
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] != "client-controlled-id"
    assert response.json()["request_id"] == response.headers["X-Request-ID"]


def test_logs_do_not_contain_filename_or_uploaded_content(client: TestClient, sample_image_bytes: bytes, caplog) -> None:
    secret_filename = "private_passport_scan_42.png"
    with caplog.at_level(logging.INFO):
        response = client.post(
            "/predict",
            files={"file": (secret_filename, sample_image_bytes, "image/png")},
            data={"model_variant": "fp32"},
        )
    assert response.status_code == 200

    serialized_records = []
    for record in caplog.records:
        extra = getattr(record, "extra_fields", None)
        serialized_records.append(record.getMessage())
        if isinstance(extra, dict):
            serialized_records.append(repr(extra))
    joined = "\n".join(serialized_records)

    assert secret_filename not in joined
    assert "passport" not in joined
    assert "data:image/png;base64" not in joined
    events = {getattr(record, "event", None) for record in caplog.records}
    assert "http_request" in events
    assert "inference_completed" in events
    assert "validation_error" not in events
