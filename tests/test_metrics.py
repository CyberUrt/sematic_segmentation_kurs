from __future__ import annotations

from fastapi.testclient import TestClient


def test_metrics_endpoint_returns_prometheus_text(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers.get("Cache-Control") == "no-store"

    text = response.text
    assert "# HELP roadseg_" in text
    assert 'roadseg_model_loaded{variant="fp32"} 1.0' in text
    assert 'roadseg_model_loaded{variant="int8"} 1.0' in text
    assert "roadseg_http_requests_total" in text
    assert "python_info" in text
    assert "roadseg_service_uptime_seconds" in text


def test_metrics_reflect_successful_prediction(client: TestClient, prediction) -> None:
    assert prediction.status_code == 200
    payload = prediction.json()

    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text

    variant = payload["model"]["variant"]
    dominant_id = str(payload["result"]["dominant_class"]["id"])
    dominant_name = payload["result"]["dominant_class"]["name_en"]
    assert f'roadseg_predictions_total{{outcome="success",variant="{variant}"}}' in text
    assert f'roadseg_dominant_class_total{{class_id="{dominant_id}",class_name="{dominant_name}"}}' in text
    assert f'roadseg_inference_duration_seconds_bucket{{le="2.0",variant="{variant}"}}' in text
    assert 'roadseg_http_requests_total{method="POST",route="/predict",status="200"}' in text


def test_metrics_record_validation_errors_without_user_data(
    client: TestClient,
    sample_image_bytes: bytes,
) -> None:
    response = client.post(
        "/predict",
        files={"file": ("secret_client_filename.png", b"not-an-image", "image/png")},
        data={"model_variant": "fp32"},
    )
    assert response.status_code == 422

    validation_response = client.post(
        "/predict",
        files={"file": ("secret_client_filename.png", sample_image_bytes, "image/png")},
        data={"overlay_alpha": "5"},
    )
    assert validation_response.status_code == 422

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    text = metrics_response.text
    assert 'roadseg_prediction_errors_total{code="INVALID_IMAGE"}' in text
    assert 'roadseg_prediction_errors_total{code="VALIDATION_ERROR"}' in text
    assert 'outcome="error"' in text

    assert "secret_client_filename" not in text
    assert response.headers["X-Request-ID"] not in text


def test_metrics_endpoint_is_not_in_openapi_schema(client: TestClient) -> None:
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    assert "/metrics" not in schema.json()["paths"]
