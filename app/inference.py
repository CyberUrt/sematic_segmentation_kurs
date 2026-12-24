from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from .classes import (
    CLASSES,
    CLASS_BY_ID,
    NUM_CLASSES,
    OBJECT_CLASS_IDS,
    PALETTE,
    SOURCES,
    TEST_METRICS,
)
from .config import Settings
from .errors import AppError

logger = logging.getLogger("app.inference")

TARGET_HEIGHT = 352
TARGET_WIDTH = 480
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
TILE_ROWS = 6
TILE_COLS = 8
MAX_BBOXES = 16
SUPPORTED_FORMAT_LABEL = "JPEG, PNG, WebP, BMP"

DEFAULT_METADATA: dict[str, Any] = {
    "model_name": "FPN MobileNetV2 (CamVid)",
    "model_version": "fpn-mobilenetv2-camvid-1.0.0",
    "architecture": "FPN",
    "encoder": "mobilenet_v2",
    "task": "semantic_segmentation",
    "dataset": "CamVid (11 classes)",
    "num_classes": NUM_CLASSES,
    "opset": 17,
    "variants": {
        "fp32": {
            "file": "model_fpn_fp32.onnx",
            "external_data": ["model_fpn_fp32.onnx.data"],
            "precision": "FP32",
            "description": "Полноточная модель; рекомендуется для минимального времени ответа на CPU.",
        },
        "int8": {
            "file": "model_fpn_int8.onnx",
            "external_data": [],
            "precision": "INT8 (dynamic quantization)",
            "description": "Компактная модель; на CPU медленнее FP32.",
        },
    },
    "test_metrics": {
        "miou_percent": TEST_METRICS["miou"],
        "pixel_accuracy_percent": TEST_METRICS["pixel_accuracy"],
        "rare_dice_percent": TEST_METRICS["rare_dice"],
        "sign_dice_percent": TEST_METRICS["sign_dice"],
        "pedestrian_dice_percent": TEST_METRICS["pedestrian_dice"],
        "bicyclist_dice_percent": TEST_METRICS["bicyclist_dice"],
    },
}


class ModelLoadError(RuntimeError):
    pass


@dataclass(slots=True)
class ModelVariant:
    name: str
    path: Path
    precision: str
    description: str
    session: ort.InferenceSession
    input_name: str
    output_name: str
    sha256: str
    size_mb: float
    load_time_ms: float

    def runtime_info(self) -> dict[str, str]:
        return {
            "name": "onnxruntime",
            "version": ort.__version__,
            "provider": "CPUExecutionProvider",
        }


@dataclass(slots=True)
class PreprocessResult:
    tensor: np.ndarray
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    resize_scale: float
    crop_left: int
    crop_top: int
    resized_image: Image.Image


@dataclass(slots=True)
class DecodedImage:
    image: Image.Image
    image_format: str
    nbytes: int


def _load_metadata(model_dir: Path) -> tuple[dict[str, Any], str | None]:

    path = model_dir / "model_metadata.json"
    if not path.is_file():
        return json.loads(json.dumps(DEFAULT_METADATA)), f"Файл метаданных не найден: {path}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("корень JSON должен быть объектом")
    except (OSError, ValueError) as exc:
        logger.warning("Не удалось прочитать model_metadata.json: %s", exc)
        return json.loads(json.dumps(DEFAULT_METADATA)), f"model_metadata.json повреждён: {exc}"

    merged = json.loads(json.dumps(DEFAULT_METADATA))
    merged.update(data)
    if not isinstance(merged.get("variants"), dict):
        merged["variants"] = DEFAULT_METADATA["variants"]
    return merged, None


def _sha256_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _create_session(path: Path, settings: Settings) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = settings.ort_intra_op_threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _validate_io(session: ort.InferenceSession, variant: str) -> tuple[str, str]:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ModelLoadError(
            f"Вариант {variant}: ожидается 1 вход и 1 выход, получено {len(inputs)} и {len(outputs)}"
        )
    inp, out = inputs[0], outputs[0]
    in_shape = list(inp.shape)
    out_shape = list(out.shape)
    if in_shape[1:] != [3, TARGET_HEIGHT, TARGET_WIDTH]:
        raise ModelLoadError(f"Вариант {variant}: неожиданная форма входа {in_shape}")
    if out_shape[1:] != [NUM_CLASSES, TARGET_HEIGHT, TARGET_WIDTH]:
        raise ModelLoadError(f"Вариант {variant}: неожиданная форма выхода {out_shape}")
    if inp.type != "tensor(float)":
        raise ModelLoadError(f"Вариант {variant}: ожидается tensor(float), получено {inp.type}")
    if out.type != "tensor(float)":
        raise ModelLoadError(f"Вариант {variant}: ожидается tensor(float), получено {out.type}")
    return inp.name, out.name


def decode_upload(data: bytes, settings: Settings) -> DecodedImage:

    if not data:
        raise AppError(422, "EMPTY_FILE", "Файл пустой. Загрузите изображение в формате JPEG, PNG, WebP или BMP.")
    if len(data) > settings.max_upload_bytes:
        raise AppError(
            413,
            "FILE_TOO_LARGE",
            f"Размер файла превышает допустимый лимит {settings.max_upload_mb:g} МБ.",
        )

    try:
        with Image.open(io.BytesIO(data)) as opened:
            image_format = (opened.format or "").upper()
            if image_format not in settings.allowed_formats:
                raise AppError(
                    415,
                    "UNSUPPORTED_FORMAT",
                    (
                        f"Формат изображения «{image_format or 'неизвестен'}» не поддерживается. "
                        f"Допустимые форматы: {SUPPORTED_FORMAT_LABEL}."
                    ),
                )

            width, height = opened.size
            if width <= 0 or height <= 0:
                raise AppError(422, "INVALID_IMAGE", "Изображение имеет некорректные размеры.")
            if width * height > settings.max_image_pixels:
                raise AppError(
                    422,
                    "IMAGE_TOO_LARGE",
                    (
                        f"Изображение содержит {width * height:,} пикселей, что больше лимита "
                        f"{settings.max_image_pixels:,}. Уменьшите изображение перед загрузкой."
                    ).replace(",", " "),
                )
            if min(width, height) < settings.min_image_side:
                raise AppError(
                    422,
                    "IMAGE_TOO_SMALL",
                    (
                        f"Изображение слишком маленькое ({width}×{height} px). "
                        f"Минимальная сторона — {settings.min_image_side} px."
                    ),
                )
            aspect = max(width / height, height / width)
            if aspect > settings.max_aspect_ratio:
                raise AppError(
                    422,
                    "IMAGE_ASPECT_RATIO",
                    (
                        f"Слишком вытянутое изображение ({width}×{height} px). "
                        f"Допустимое соотношение сторон — не более {settings.max_aspect_ratio:g}:1."
                    ),
                )

            if getattr(opened, "is_animated", False):
                opened.seek(0)
            opened.load()
            transposed = ImageOps.exif_transpose(opened)

            if transposed.mode in {"RGBA", "LA"} or (
                transposed.mode == "P" and "transparency" in transposed.info
            ):
                rgba = transposed.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.getchannel("A"))
                rgb = background
            else:
                rgb = transposed.convert("RGB")
            rgb.load()
    except AppError:
        raise
    except Image.DecompressionBombError as exc:
        raise AppError(
            422,
            "IMAGE_TOO_LARGE",
            "Изображение слишком большое для безопасной обработки. Уменьшите его размер.",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise AppError(
            422,
            "INVALID_IMAGE",
            (
                "Не удалось декодировать изображение: файл повреждён или не является изображением "
                f"поддерживаемого формата ({SUPPORTED_FORMAT_LABEL})."
            ),
        ) from exc

    return DecodedImage(image=rgb, image_format=image_format, nbytes=len(data))


def preprocess_image(image: Image.Image) -> PreprocessResult:

    original_width, original_height = image.size
    scale = max(TARGET_WIDTH / original_width, TARGET_HEIGHT / original_height)
    resized_width = max(TARGET_WIDTH, int(round(original_width * scale)))
    resized_height = max(TARGET_HEIGHT, int(round(original_height * scale)))

    if (resized_width, resized_height) != (original_width, original_height):
        resized_image = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    else:
        resized_image = image.copy()

    crop_left = (resized_width - TARGET_WIDTH) // 2
    crop_top = (resized_height - TARGET_HEIGHT) // 2
    crop_box = (crop_left, crop_top, crop_left + TARGET_WIDTH, crop_top + TARGET_HEIGHT)
    cropped = resized_image.crop(crop_box)

    array = np.asarray(cropped, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.ascontiguousarray(array.transpose(2, 0, 1)[np.newaxis, ...], dtype=np.float32)

    return PreprocessResult(
        tensor=tensor,
        original_width=original_width,
        original_height=original_height,
        resized_width=resized_width,
        resized_height=resized_height,
        resize_scale=resized_height / original_height,
        crop_left=crop_left,
        crop_top=crop_top,
        resized_image=resized_image,
    )


def softmax_nchw(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def compute_tile_ci95(pred: np.ndarray, share_by_class: dict[int, float]) -> dict[int, tuple[float, float]]:

    row_edges = np.linspace(0, TARGET_HEIGHT, TILE_ROWS + 1).astype(int)
    col_edges = np.linspace(0, TARGET_WIDTH, TILE_COLS + 1).astype(int)
    tile_shares = np.zeros((TILE_ROWS * TILE_COLS, NUM_CLASSES), dtype=np.float64)
    t = 0
    for r in range(TILE_ROWS):
        r0, r1 = int(row_edges[r]), int(row_edges[r + 1])
        for c in range(TILE_COLS):
            c0, c1 = int(col_edges[c]), int(col_edges[c + 1])
            tile = pred[r0:r1, c0:c1].reshape(-1)
            counts = np.bincount(tile, minlength=NUM_CLASSES)
            tile_shares[t] = counts / max(tile.size, 1)
            t += 1

    result: dict[int, tuple[float, float]] = {}
    n_tiles = tile_shares.shape[0]
    for class_id in range(NUM_CLASSES):
        share = share_by_class[class_id]
        values = tile_shares[:, class_id]
        if n_tiles > 1:
            standard_error = float(values.std(ddof=1) / math.sqrt(n_tiles))
        else:
            standard_error = 0.0
        half_width = 1.959963984540054 * standard_error
        low = max(0.0, share - half_width)
        high = min(1.0, share + half_width)
        result[class_id] = (round(low * 100, 2), round(high * 100, 2))
    return result


def build_class_predictions(
    pred: np.ndarray,
    probabilities: np.ndarray,
) -> list[dict[str, Any]]:

    total_pixels = pred.size
    pred_flat = pred.reshape(-1)
    counts = np.bincount(pred_flat, minlength=NUM_CLASSES)
    shares = {c: float(counts[c]) / total_pixels for c in range(NUM_CLASSES)}
    cis = compute_tile_ci95(pred, shares)

    results: list[dict[str, Any]] = []
    for info in CLASSES:
        count = int(counts[info.id])
        if count:
            mask = pred == info.id
            mean_conf = float(probabilities[info.id][mask].mean() * 100.0)
        else:
            mean_conf = 0.0
        results.append(
            {
                "id": info.id,
                "name_en": info.name_en,
                "name_ru": info.name_ru,
                "short_ru": info.short_ru,
                "color": info.color,
                "is_object": info.is_object,
                "share_percent": round(shares[info.id] * 100.0, 2),
                "share_ci95_percent": cis[info.id],
                "mean_confidence_percent": round(mean_conf, 2),
                "pixel_count": count,
                "_share": shares[info.id],
            }
        )
    results.sort(key=lambda item: (-item["_share"], item["id"]))
    for item in results:
        item.pop("_share", None)
    return results


def compute_bboxes(
    pred: np.ndarray,
    proc: PreprocessResult,
    min_area_percent: float,
) -> list[dict[str, Any]]:

    total_pixels = pred.size
    orig_w, orig_h = proc.original_width, proc.original_height
    boxes: list[dict[str, Any]] = []

    for class_id in sorted(OBJECT_CLASS_IDS):
        info = CLASS_BY_ID[class_id]
        mask = pred == class_id
        count = int(mask.sum())
        if count == 0:
            continue
        share_pct = count / total_pixels * 100.0
        if share_pct < min_area_percent:
            continue

        ys, xs = np.nonzero(mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1

        rx0 = x0 + proc.crop_left
        rx1 = x1 + proc.crop_left
        ry0 = y0 + proc.crop_top
        ry1 = y1 + proc.crop_top

        ox0 = int(round(rx0 / proc.resized_width * orig_w))
        ox1 = int(round(rx1 / proc.resized_width * orig_w))
        oy0 = int(round(ry0 / proc.resized_height * orig_h))
        oy1 = int(round(ry1 / proc.resized_height * orig_h))

        ox0 = max(0, min(orig_w - 1, ox0))
        ox1 = max(ox0 + 1, min(orig_w, ox1))
        oy0 = max(0, min(orig_h - 1, oy0))
        oy1 = max(oy0 + 1, min(orig_h, oy1))
        if ox1 <= ox0:
            ox1 = min(orig_w, ox0 + 1)
            ox0 = max(0, ox1 - 1)
        if oy1 <= oy0:
            oy1 = min(orig_h, oy0 + 1)
            oy0 = max(0, oy1 - 1)

        box_w = ox1 - ox0
        box_h = oy1 - oy0
        boxes.append(
            {
                "class_id": class_id,
                "class_name_ru": info.name_ru,
                "class_name_en": info.name_en,
                "color": info.color,
                "x": ox0,
                "y": oy0,
                "width": box_w,
                "height": box_h,
                "x_norm": round(ox0 / orig_w, 4),
                "y_norm": round(oy0 / orig_h, 4),
                "width_norm": round(box_w / orig_w, 4),
                "height_norm": round(box_h / orig_h, 4),
                "area_percent": round(box_w * box_h / (orig_w * orig_h) * 100.0, 2),
                "_class_share": share_pct,
            }
        )

    boxes.sort(key=lambda b: (-b["_class_share"], b["class_id"]))
    boxes = boxes[:MAX_BBOXES]
    for box in boxes:
        box.pop("_class_share", None)
    return boxes


def build_recommendations(present: set[int], dominant_id: int) -> list[str]:

    recommendations: list[str] = []

    if present & {9, 10}:
        names = []
        if 9 in present:
            names.append("пешеходы")
        if 10 in present:
            names.append("велосипедисты")
        recommendations.append(
            f"В кадре обнаружены {' и '.join(names)}. Это редкие классы (IoU 52,4% и 55,9% на тесте): "
            "проверьте их границы и возможные пропуски вручную."
        )
    elif 8 in present:
        recommendations.append(
            "Обнаружен автомобиль (IoU 79,9% на тесте). Мелкие или сильно перекрытые автомобили "
            "могут не попасть в маску."
        )

    if present & {2, 6, 7}:
        recommendations.append(
            "Присутствуют тонкие или редкие классы (столб, дорожный знак, ограждение). Их IoU на тесте "
            "составляет 18,6–40,0%, поэтому используйте такие области только как черновую подсказку."
        )

    if not (present & {2, 6, 8, 9, 10}):
        recommendations.append(
            "Подвижные объекты и дорожные знаки не выделены. Если они могут быть в кадре, проверьте "
            "изображение вручную: модель склонна пропускать мелкие объекты."
        )

    if dominant_id in {0, 1, 3}:
        recommendations.append(
            "Основу кадра составляют дорога, небо или здания — крупные области сегментируются надёжнее "
            "всего (IoU 81,7–94,2%)."
        )

    recommendations.append(
        "Модель обучена на дневных городских сценах CamVid (Великобритания). На ночных, зимних "
        "и непривычных сценах, а также при сильных перекрытиях качество может снижаться."
    )
    return recommendations[:5]


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _draw_bboxes(
    image: Image.Image,
    bboxes: list[dict[str, Any]],
    orig_w: int,
    orig_h: int,
) -> Image.Image:

    viz_w, viz_h = image.size
    canvas = image.convert("RGBA")
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = _font(13)
    sx = viz_w / orig_w
    sy = viz_h / orig_h

    for box in bboxes:
        x0 = int(round(box["x"] * sx))
        y0 = int(round(box["y"] * sy))
        x1 = int(round((box["x"] + box["width"]) * sx)) - 1
        y1 = int(round((box["y"] + box["height"]) * sy)) - 1
        x0 = max(0, min(viz_w - 2, x0))
        y0 = max(0, min(viz_h - 2, y0))
        x1 = max(x0 + 1, min(viz_w - 1, x1))
        y1 = max(y0 + 1, min(viz_h - 1, y1))
        r, g, b = _hex_to_rgb(box["color"])

        draw.rectangle((x0, y0, x1, y1), outline=(10, 15, 30, 220), width=4)
        draw.rectangle((x0, y0, x1, y1), outline=(r, g, b, 255), width=2)

        label = box["class_name_en"]
        text_box = draw.textbbox((0, 0), label, font=font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        pad = 4
        label_w = text_w + pad * 2 + 8
        label_h = text_h + pad * 2
        lx = min(max(0, x0), max(0, viz_w - label_w))
        ly = y0 - label_h - 2
        if ly < 0:
            ly = min(y1 + 2, viz_h - label_h)
        ly = max(0, min(viz_h - label_h, ly))
        draw.rounded_rectangle((lx, ly, lx + label_w, ly + label_h), radius=3, fill=(10, 15, 30, 225))
        draw.rectangle((lx, ly, lx + 5, ly + label_h), fill=(r, g, b, 255))
        draw.text((lx + 5 + pad, ly + pad - 1), label, font=font, fill=(248, 250, 252, 255))

    return canvas.convert("RGB")


def render_visuals(
    proc: PreprocessResult,
    pred: np.ndarray,
    bboxes: list[dict[str, Any]],
    *,
    overlay_alpha: float,
    draw_boxes: bool,
    max_side: int,
) -> dict[str, Any]:

    resized_w, resized_h = proc.resized_width, proc.resized_height
    left, top = proc.crop_left, proc.crop_top
    palette_np = np.asarray(PALETTE, dtype=np.uint8)
    colorized = palette_np[pred]

    base = np.asarray(proc.resized_image.convert("RGB"), dtype=np.uint8).copy()
    overlay = base.astype(np.float32)
    analyzed_base = base[top : top + TARGET_HEIGHT, left : left + TARGET_WIDTH].astype(np.float32)
    overlay[top : top + TARGET_HEIGHT, left : left + TARGET_WIDTH] = (
        analyzed_base * (1.0 - overlay_alpha) + colorized.astype(np.float32) * overlay_alpha
    )

    outside = np.ones((resized_h, resized_w), dtype=bool)
    outside[top : top + TARGET_HEIGHT, left : left + TARGET_WIDTH] = False
    if outside.any():
        overlay[outside] *= 0.35

    mask_canvas = np.empty((resized_h, resized_w, 3), dtype=np.uint8)
    mask_canvas[:, :] = (17, 24, 39)
    mask_canvas[top : top + TARGET_HEIGHT, left : left + TARGET_WIDTH] = colorized

    overlay_img = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    mask_img = Image.fromarray(mask_canvas)

    scale = min(1.0, max_side / max(proc.original_width, proc.original_height))
    viz_w = max(1, int(round(proc.original_width * scale)))
    viz_h = max(1, int(round(proc.original_height * scale)))
    if overlay_img.size != (viz_w, viz_h):
        overlay_img = overlay_img.resize((viz_w, viz_h), Image.Resampling.LANCZOS)
        mask_img = mask_img.resize((viz_w, viz_h), Image.Resampling.NEAREST)

    boxes_drawn = False
    if draw_boxes and bboxes:
        overlay_img = _draw_bboxes(overlay_img, bboxes, proc.original_width, proc.original_height)
        boxes_drawn = True

    return {
        "mask_data_url": _png_data_url(mask_img),
        "overlay_data_url": _png_data_url(overlay_img),
        "width": viz_w,
        "height": viz_h,
        "boxes_drawn": boxes_drawn,
    }


def _png_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=6)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class Segmenter:

    def __init__(
        self,
        metadata: dict[str, Any],
        variants: dict[str, ModelVariant],
        *,
        default_variant: str,
        ort_version: str,
        providers: list[str],
        intra_op_threads: int,
        metadata_warning: str | None = None,
    ) -> None:
        self.metadata = metadata
        self.variants = variants
        self._requested_default = default_variant
        self.ort_version = ort_version
        self.providers = providers
        self.intra_op_threads = intra_op_threads
        self.metadata_warning = metadata_warning

    @property
    def default_variant(self) -> str:
        if self._requested_default in self.variants:
            return self._requested_default
        if self.variants:
            return next(iter(self.variants))
        return self._requested_default

    @property
    def loaded(self) -> bool:
        return bool(self.variants)

    def variant_configs(self) -> list[str]:
        configured = list(self.metadata.get("variants", {}).keys())
        for name in ("fp32", "int8"):
            if name not in configured:
                configured.append(name)
        return configured

    def model_health(self) -> dict[str, Any]:
        variants_list: list[dict[str, Any]] = []
        for name in self.variant_configs():
            cfg = self.metadata.get("variants", {}).get(name, {})
            loaded = self.variants.get(name)
            variants_list.append(
                {
                    "name": name,
                    "available": loaded is not None,
                    "precision": cfg.get("precision", name.upper()),
                    "size_mb": round(loaded.size_mb, 3) if loaded else None,
                    "sha256": loaded.sha256 if loaded else None,
                    "description": cfg.get("description"),
                }
            )
        return {
            "name": self.metadata.get("model_name", DEFAULT_METADATA["model_name"]),
            "version": self.metadata.get("model_version", DEFAULT_METADATA["model_version"]),
            "architecture": self.metadata.get("architecture", "FPN"),
            "encoder": self.metadata.get("encoder", "mobilenet_v2"),
            "dataset": self.metadata.get("dataset", "CamVid (11 classes)"),
            "loaded": self.loaded,
            "default_variant": self.default_variant,
            "input_width": TARGET_WIDTH,
            "input_height": TARGET_HEIGHT,
            "opset": self.metadata.get("opset", 17),
            "variants": variants_list,
        }

    def _resolve_variant(self, requested: str | None) -> ModelVariant:
        name = requested or self.default_variant
        if name not in self.variant_configs():
            available = ", ".join(self.variant_configs())
            raise AppError(422, "INVALID_MODEL_VARIANT", f"Неизвестный вариант модели «{name}». Доступные: {available}.")
        variant = self.variants.get(name)
        if variant is None:
            raise AppError(
                503,
                "MODEL_UNAVAILABLE",
                (
                    f"Вариант модели «{name}» недоступен: файл не найден или не загружен. "
                    "Выберите другой вариант или проверьте каталог MODEL_DIR."
                ),
            )
        return variant

    def predict(
        self,
        data: bytes,
        *,
        settings: Settings,
        variant: str | None = None,
        overlay_alpha: float = 0.5,
        min_area_percent: float = 0.2,
        draw_boxes: bool = True,
    ) -> dict[str, Any]:
        pipeline_start = time.perf_counter()
        model_variant = self._resolve_variant(variant)

        preprocess_start = time.perf_counter()
        decoded = decode_upload(data, settings)
        proc = preprocess_image(decoded.image)
        preprocess_ms = (time.perf_counter() - preprocess_start) * 1000.0

        inference_start = time.perf_counter()
        try:
            outputs = model_variant.session.run(
                [model_variant.output_name],
                {model_variant.input_name: proc.tensor},
            )
            logits = np.asarray(outputs[0], dtype=np.float32)
        except Exception as exc:
            logger.exception("ONNX Runtime inference failed (variant=%s)", model_variant.name)
            raise AppError(
                500,
                "INFERENCE_FAILED",
                "Не удалось выполнить инференс модели. Повторите запрос; если ошибка сохраняется, проверьте логи сервера.",
            ) from exc
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        postprocess_start = time.perf_counter()
        expected_shape = (1, NUM_CLASSES, TARGET_HEIGHT, TARGET_WIDTH)
        if logits.shape != expected_shape:
            logger.error("Unexpected model output shape: %s", logits.shape)
            raise AppError(500, "INFERENCE_FAILED", "Модель вернула тензор неожиданной формы.")

        probabilities = softmax_nchw(logits)[0]
        pred = np.argmax(probabilities, axis=0).astype(np.uint8)

        classes = build_class_predictions(pred, probabilities)
        present_classes = [c for c in classes if c["pixel_count"] > 0]
        present = {c["id"] for c in present_classes}
        dominant = present_classes[0]
        bboxes = compute_bboxes(pred, proc, min_area_percent)
        visuals = render_visuals(
            proc,
            pred,
            bboxes,
            overlay_alpha=overlay_alpha,
            draw_boxes=draw_boxes,
            max_side=settings.visualization_max_side,
        )
        recommendations = build_recommendations(present, dominant["id"])
        postprocess_ms = (time.perf_counter() - postprocess_start) * 1000.0
        total_ms = (time.perf_counter() - pipeline_start) * 1000.0

        return {
            "model": {
                "name": self.metadata.get("model_name", DEFAULT_METADATA["model_name"]),
                "version": self.metadata.get("model_version", DEFAULT_METADATA["model_version"]),
                "variant": model_variant.name,
                "precision": model_variant.precision,
                "format": "ONNX",
                "opset": int(self.metadata.get("opset", 17)),
                "input_width": TARGET_WIDTH,
                "input_height": TARGET_HEIGHT,
                "sha256": model_variant.sha256,
                "size_mb": round(model_variant.size_mb, 3),
                "runtime": model_variant.runtime_info(),
            },
            "timings_ms": {
                "preprocess_ms": round(preprocess_ms, 2),
                "inference_ms": round(inference_ms, 2),
                "postprocess_ms": round(postprocess_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "input": {
                "width": proc.original_width,
                "height": proc.original_height,
                "format": decoded.image_format,
                "bytes": decoded.nbytes,
                "analyzed_width": TARGET_WIDTH,
                "analyzed_height": TARGET_HEIGHT,
                "resized_width": proc.resized_width,
                "resized_height": proc.resized_height,
                "resize_scale": round(proc.resize_scale, 6),
                "crop_left": proc.crop_left,
                "crop_top": proc.crop_top,
            },
            "result": {
                "task": "semantic_segmentation",
                "dominant_class": dominant,
                "top_classes": present_classes[:3],
                "classes": classes,
                "bboxes": bboxes,
                "masks": visuals,
                "recommendations": recommendations,
                "sources": [dict(source) for source in SOURCES],
            },
        }


def load_segmenter(settings: Settings) -> Segmenter:

    metadata, metadata_warning = _load_metadata(settings.model_dir)
    if metadata_warning:
        logger.warning("%s", metadata_warning)

    configured_variants = metadata.get("variants", {})
    variants: dict[str, ModelVariant] = {}
    for name, cfg in configured_variants.items():
        if not isinstance(cfg, dict):
            continue
        file_name = cfg.get("file")
        if not file_name:
            continue
        model_path = settings.model_dir / file_name
        external_paths = [settings.model_dir / item for item in cfg.get("external_data", [])]
        required_paths = [model_path, *external_paths]
        missing = [str(p.name) for p in required_paths if not p.is_file()]
        if missing:
            logger.warning("Вариант модели %s пропущен: нет файлов %s", name, ", ".join(missing))
            continue

        started = time.perf_counter()
        try:
            session = _create_session(model_path, settings)
            input_name, output_name = _validate_io(session, name)
            digest = _sha256_files(required_paths)
            size_mb = sum(p.stat().st_size for p in required_paths) / 1e6
        except Exception as exc:
            logger.error("Не удалось загрузить вариант модели %s: %s", name, exc)
            continue
        load_ms = (time.perf_counter() - started) * 1000.0
        variants[name] = ModelVariant(
            name=name,
            path=model_path,
            precision=str(cfg.get("precision", name.upper())),
            description=str(cfg.get("description", "")),
            session=session,
            input_name=input_name,
            output_name=output_name,
            sha256=digest,
            size_mb=size_mb,
            load_time_ms=round(load_ms, 2),
        )
        logger.info(
            "Модель загружена: variant=%s size_mb=%.3f load_ms=%.1f sha256=%s",
            name,
            size_mb,
            load_ms,
            digest[:12],
        )

    return Segmenter(
        metadata=metadata,
        variants=variants,
        default_variant=settings.default_variant,
        ort_version=ort.__version__,
        providers=list(ort.get_available_providers()),
        intra_op_threads=settings.ort_intra_op_threads,
        metadata_warning=metadata_warning,
    )
