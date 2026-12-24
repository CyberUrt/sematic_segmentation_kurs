from __future__ import annotations



from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.conftest import ROOT, make_image_bytes


def _assert_error(response, status: int, code: str, contains: str | None = None) -> dict:
    assert response.status_code == status, response.text
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert set(body) == {"error"}
    error = body["error"]
    assert error["code"] == code
    assert isinstance(error["message"], str) and len(error["message"]) > 10
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert "Traceback" not in response.text
    if contains:
        assert contains.lower() in error["message"].lower()
    return error


def test_missing_file_returns_422_with_clear_message(client: TestClient) -> None:
    response = client.post("/predict")
    error = _assert_error(response, 422, "VALIDATION_ERROR")
    assert "файл" in error["message"].lower()
    assert error["details"][0]["field"] == "file"


def test_empty_file_is_rejected(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    error = _assert_error(response, 422, "EMPTY_FILE")
    assert "пуст" in error["message"].lower()


def test_corrupted_image_does_not_crash_application(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("broken.png", b"\x89PNG\r\n\x1a\n" + b"garbage" * 20, "image/png")},
    )
    error = _assert_error(response, 422, "INVALID_IMAGE")
    assert "декодировать" in error["message"].lower()

    assert client.get("/health").status_code == 200


def test_text_file_disguised_as_image_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("notes.png", "это не изображение".encode("utf-8"), "image/png")},
    )
    _assert_error(response, 422, "INVALID_IMAGE")


def test_unsupported_image_format_returns_415(client: TestClient) -> None:
    gif_bytes = make_image_bytes(120, 120, "GIF")
    response = client.post("/predict", files={"file": ("anim.gif", gif_bytes, "image/gif")})
    error = _assert_error(response, 415, "UNSUPPORTED_FORMAT")
    assert "JPEG" in error["message"]
    assert "BMP" in error["message"]


def test_too_small_image_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("tiny.png", make_image_bytes(16, 16, "PNG"), "image/png")},
    )
    error = _assert_error(response, 422, "IMAGE_TOO_SMALL")
    assert "32" in error["message"]


def test_extreme_aspect_ratio_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("panorama.png", make_image_bytes(1000, 100, "PNG"), "image/png")},
    )
    error = _assert_error(response, 422, "IMAGE_ASPECT_RATIO")
    assert "соотношение" in error["message"].lower()


def test_overlay_alpha_out_of_range_is_rejected(client: TestClient, sample_image_bytes: bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
        data={"overlay_alpha": "1.5"},
    )
    error = _assert_error(response, 422, "VALIDATION_ERROR", "overlay_alpha")
    assert error["details"][0]["field"] == "overlay_alpha"


def test_non_numeric_parameter_is_rejected(client: TestClient, sample_image_bytes: bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
        data={"overlay_alpha": "abc"},
    )
    _assert_error(response, 422, "VALIDATION_ERROR", "overlay_alpha")


def test_min_area_percent_out_of_range_is_rejected(client: TestClient, sample_image_bytes: bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
        data={"min_area_percent": "-1"},
    )
    _assert_error(response, 422, "VALIDATION_ERROR", "min_area_percent")


def test_invalid_draw_boxes_is_rejected(client: TestClient, sample_image_bytes: bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
        data={"draw_boxes": "maybe"},
    )
    _assert_error(response, 422, "VALIDATION_ERROR", "draw_boxes")


def test_unknown_model_variant_is_rejected(client: TestClient, sample_image_bytes: bytes) -> None:
    response = client.post(
        "/predict",
        files={"file": ("scene.png", sample_image_bytes, "image/png")},
        data={"model_variant": "fp16"},
    )
    error = _assert_error(response, 422, "INVALID_MODEL_VARIANT")
    assert "fp32" in error["message"] and "int8" in error["message"]


def test_file_over_custom_limit_returns_413() -> None:
    settings = Settings(
        model_dir=ROOT / "models",
        ort_intra_op_threads=1,
        max_upload_mb=0.001,
    )
    application = create_app(settings)
    with TestClient(application) as custom_client:
        response = custom_client.post(
            "/predict",
            files={"file": ("big.png", b"\x00" * 4096, "image/png")},
        )
        error = _assert_error(response, 413, "FILE_TOO_LARGE")
        assert "МБ" in error["message"]


def test_image_over_custom_pixel_limit_is_rejected() -> None:
    settings = Settings(
        model_dir=ROOT / "models",
        ort_intra_op_threads=1,
        max_image_pixels=352 * 480,
    )
    application = create_app(settings)
    with TestClient(application) as custom_client:
        response = custom_client.post(
            "/predict",
            files={"file": ("large.png", make_image_bytes(700, 500, "PNG"), "image/png")},
        )
        error = _assert_error(response, 422, "IMAGE_TOO_LARGE")
        assert "лимита" in error["message"].lower()
