from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.classes import CLASSES, NUM_CLASSES
from app.config import Settings
from app.errors import AppError
from app.inference import (
    TARGET_HEIGHT,
    TARGET_WIDTH,
    build_class_predictions,
    build_recommendations,
    compute_bboxes,
    compute_tile_ci95,
    decode_upload,
    preprocess_image,
    render_visuals,
    softmax_nchw,
)


def _settings(**overrides) -> Settings:
    return Settings(**overrides)


def test_decode_upload_rejects_empty_bytes() -> None:
    with pytest.raises(AppError) as exc_info:
        decode_upload(b"", _settings())
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "EMPTY_FILE"


def test_decode_upload_composites_rgba_on_white() -> None:
    image = Image.new("RGBA", (64, 64), (200, 10, 10, 0))
    image.putpixel((0, 0), (10, 20, 30, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    decoded = decode_upload(buffer.getvalue(), _settings())
    assert decoded.image.mode == "RGB"
    assert decoded.image_format == "PNG"
    assert decoded.image.getpixel((10, 10)) == (255, 255, 255)
    assert decoded.image.getpixel((0, 0)) == (10, 20, 30)


def test_preprocess_matches_training_crop_for_native_resolution() -> None:
    image = Image.new("RGB", (480, 360), (255, 128, 0))
    result = preprocess_image(image)

    assert result.tensor.shape == (1, 3, TARGET_HEIGHT, TARGET_WIDTH)
    assert result.tensor.dtype == np.float32
    assert result.resized_width == 480 and result.resized_height == 360
    assert result.crop_left == 0 and result.crop_top == 4
    assert result.original_width == 480 and result.original_height == 360
    assert np.isfinite(result.tensor).all()
    expected_r = (255 / 255.0 - 0.485) / 0.229
    assert abs(float(result.tensor[0, 0, 0, 0]) - expected_r) < 1e-4
    assert result.tensor.flags["C_CONTIGUOUS"]


def test_preprocess_resize_to_cover_square_image() -> None:
    image = Image.new("RGB", (600, 600), (0, 255, 0))
    result = preprocess_image(image)

    assert result.resized_width == 480 and result.resized_height == 480
    assert result.crop_left == 0 and result.crop_top == 64
    assert result.tensor.shape == (1, 3, TARGET_HEIGHT, TARGET_WIDTH)
    assert result.resize_scale == pytest.approx(480 / 600)


def test_softmax_is_numerically_stable_and_sums_to_one() -> None:
    logits = np.array([[[[1000.0]], [[1000.0]], [[0.0]], [[-1000.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]], [[0.0]]]], dtype=np.float32)
    probabilities = softmax_nchw(logits)
    assert np.isfinite(probabilities).all()
    total = probabilities.sum(axis=1)
    assert np.allclose(total, 1.0, atol=1e-6)
    assert probabilities[0, 0, 0, 0] == pytest.approx(0.5, abs=1e-6)
    assert probabilities[0, 3, 0, 0] == pytest.approx(0.0, abs=1e-30)


def test_tile_ci95_bounds_and_absent_class() -> None:
    pred = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)
    pred[:, TARGET_WIDTH // 2 :] = 3
    shares = {class_id: float(np.mean(pred == class_id)) for class_id in range(NUM_CLASSES)}
    cis = compute_tile_ci95(pred, shares)

    assert cis[0][0] == 35.71 and cis[0][1] == 64.29
    assert cis[3][0] == 35.71 and cis[3][1] == 64.29
    assert cis[0][0] <= shares[0] * 100 <= cis[0][1]
    assert cis[1] == (0.0, 0.0)
    for low, high in cis.values():
        assert 0.0 <= low <= high <= 100.0


def test_build_class_predictions_orders_by_share_and_computes_confidence() -> None:
    pred = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)
    pred[100:200, 50:150] = 9
    probabilities = np.full((NUM_CLASSES, TARGET_HEIGHT, TARGET_WIDTH), 0.01, dtype=np.float32)
    probabilities[0] = 0.8
    probabilities[9][pred == 9] = 0.9

    items = build_class_predictions(pred, probabilities)
    assert len(items) == 11
    assert items[0]["id"] == 0
    assert items[1]["id"] == 9
    assert items[0]["share_percent"] == 94.08
    assert items[1]["share_percent"] == 5.92
    assert items[1]["mean_confidence_percent"] == 90.0
    assert items[1]["share_ci95_percent"][0] > 0
    assert [item["share_percent"] for item in items] == sorted(
        [item["share_percent"] for item in items], reverse=True
    )


def test_compute_bboxes_maps_coordinates_back_to_original_frame() -> None:
    image = Image.new("RGB", (480, 360), (0, 0, 0))
    proc = preprocess_image(image)
    pred = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)
    pred[100:200, 50:150] = 9
    bboxes = compute_bboxes(pred, proc, min_area_percent=0.2)

    assert len(bboxes) == 1
    box = bboxes[0]
    assert box["class_id"] == 9
    assert box["class_name_ru"] == "Пешеход"
    assert (box["x"], box["y"]) == (50, 104)
    assert (box["width"], box["height"]) == (100, 100)
    assert 0 <= box["x_norm"] <= 1 and 0 <= box["width_norm"] <= 1
    assert box["area_percent"] == pytest.approx(100 * 100 / (480 * 360) * 100, abs=0.01)


def test_compute_bboxes_respects_min_area_percent() -> None:
    image = Image.new("RGB", (480, 360), (0, 0, 0))
    proc = preprocess_image(image)
    pred = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)
    pred[10:20, 10:20] = 2

    assert compute_bboxes(pred, proc, min_area_percent=0.2) == []
    assert len(compute_bboxes(pred, proc, min_area_percent=0.05)) == 1


def test_render_visuals_produces_valid_png_and_draws_boxes() -> None:
    image = Image.new("RGB", (480, 360), (40, 80, 120))
    proc = preprocess_image(image)
    pred = np.zeros((TARGET_HEIGHT, TARGET_WIDTH), dtype=np.uint8)
    pred[100:200, 50:150] = 9
    bboxes = compute_bboxes(pred, proc, min_area_percent=0.2)

    without_boxes = render_visuals(proc, pred, bboxes, overlay_alpha=0.5, draw_boxes=False, max_side=1280)
    with_boxes = render_visuals(proc, pred, bboxes, overlay_alpha=0.5, draw_boxes=True, max_side=1280)
    assert without_boxes["boxes_drawn"] is False
    assert with_boxes["boxes_drawn"] is True
    assert with_boxes["overlay_data_url"] != without_boxes["overlay_data_url"]
    assert with_boxes["width"] == 480 and with_boxes["height"] == 360
    assert with_boxes["mask_data_url"].startswith("data:image/png;base64,")


def test_recommendations_depend_on_predicted_classes() -> None:
    rare = build_recommendations({2, 3, 9, 10}, dominant_id=3)
    assert any("пешеход" in text.lower() or "велосипед" in text.lower() for text in rare)
    assert any("столб" in text.lower() and "знак" in text.lower() for text in rare)
    assert any("CamVid" in text for text in rare)

    empty = build_recommendations({0, 1, 3}, dominant_id=3)
    assert any("не выделены" in text.lower() for text in empty)
    assert len(empty) >= 2


def test_all_class_metadata_is_consistent() -> None:
    assert len(CLASSES) == 11
    assert len({item.id for item in CLASSES}) == 11
    assert len({item.color for item in CLASSES}) == 11
    assert [item.id for item in CLASSES] == list(range(11))
    for item in CLASSES:
        assert 0 <= item.test_iou <= 100
        assert item.color.startswith("#")
        assert item.name_ru and item.name_en
