from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_image_bytes(
    width: int = 480,
    height: int = 360,
    fmt: str = "PNG",
    *,
    mode: str = "RGB",
) -> bytes:

    yy, xx = np.mgrid[0:height, 0:width]
    red = (xx * 255 / max(width - 1, 1)).astype(np.uint8)
    green = (yy * 255 / max(height - 1, 1)).astype(np.uint8)
    blue = ((xx + yy) * 127 / max(width + height - 2, 1)).astype(np.uint8)
    array = np.stack([red, green, blue], axis=-1).astype(np.uint8)
    image = Image.fromarray(array)
    if mode == "RGBA":
        image = image.convert("RGBA")
    elif mode == "L":
        image = image.convert("L")
    elif mode == "P":
        image = image.convert("P", palette=Image.Palette.ADAPTIVE)
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def client():
    from app.main import app as fastapi_app

    with TestClient(fastapi_app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def sample_image_bytes() -> bytes:
    return make_image_bytes(480, 360, "PNG")


@pytest.fixture(scope="session")
def prediction(client: TestClient, sample_image_bytes: bytes):
    response = client.post(
        "/predict",
        files={"file": ("sample_scene.png", sample_image_bytes, "image/png")},
        data={
            "model_variant": "fp32",
            "overlay_alpha": "0.55",
            "min_area_percent": "0.2",
            "draw_boxes": "true",
        },
    )
    assert response.status_code == 200, response.text
    return response
