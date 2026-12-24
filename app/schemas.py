from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorInfo(BaseModel):
    code: str = Field(description="Машиночитаемый код ошибки", examples=["INVALID_IMAGE"])
    message: str = Field(description="Понятное человеку сообщение на русском языке")
    request_id: str | None = Field(default=None, description="Идентификатор запроса для поиска в логах")
    details: list[dict[str, str]] | None = Field(default=None, description="Детали валидации полей")


class ErrorResponse(BaseModel):
    error: ErrorInfo


class VariantHealth(BaseModel):
    name: str
    available: bool
    precision: str
    size_mb: float | None = None
    sha256: str | None = None
    description: str | None = None


class ModelHealth(BaseModel):
    name: str
    version: str
    architecture: str
    encoder: str
    dataset: str
    loaded: bool
    default_variant: str
    input_width: int
    input_height: int
    opset: int | None = None
    variants: list[VariantHealth]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    model_loaded: bool
    model: ModelHealth
    runtime: dict[str, object]
    uptime_s: float
    timestamp: str


class ClassDescriptor(BaseModel):
    id: int
    name_en: str
    name_ru: str
    short_ru: str
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    is_object: bool
    test_iou_percent: float
    test_dice_percent: float


class LimitsInfo(BaseModel):
    max_upload_mb: float
    max_image_pixels: int
    min_image_side: int
    max_aspect_ratio: float
    allowed_formats: list[str]


class SourceInfo(BaseModel):
    title: str
    url: str


class InfoResponse(BaseModel):
    service: str
    version: str
    model: ModelHealth
    classes: list[ClassDescriptor]
    limits: LimitsInfo
    metrics: dict[str, float | str]
    sources: list[SourceInfo]


class RuntimeInfo(BaseModel):
    name: str = "onnxruntime"
    version: str
    provider: str = "CPUExecutionProvider"


class ModelUsedInfo(BaseModel):
    name: str
    version: str
    variant: str
    precision: str
    format: str = "ONNX"
    opset: int | None = None
    input_width: int
    input_height: int
    sha256: str
    size_mb: float
    runtime: RuntimeInfo


class TimingsMs(BaseModel):
    preprocess_ms: float = Field(ge=0, description="Декодирование, масштабирование, кроп и нормализация")
    inference_ms: float = Field(ge=0, description="Вызов ONNX Runtime")
    postprocess_ms: float = Field(ge=0, description="Softmax, маска, рамки, PNG и рекомендации")
    total_ms: float = Field(ge=0, description="Полное время обработки запроса внутри пайплайна")


class InputInfo(BaseModel):
    width: int
    height: int
    format: str
    bytes: int
    analyzed_width: int
    analyzed_height: int
    resized_width: int
    resized_height: int
    resize_scale: float
    crop_left: int
    crop_top: int


class ClassPrediction(BaseModel):
    id: int
    name_en: str
    name_ru: str
    short_ru: str
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    is_object: bool
    share_percent: float = Field(ge=0, le=100, description="Доля пикселей кадра, отнесённых к классу")
    share_ci95_percent: tuple[float, float] = Field(
        description="95% доверительный интервал доли по 48 тайлам (8x6), в процентных пунктах"
    )
    mean_confidence_percent: float = Field(
        ge=0, le=100, description="Средняя softmax-уверенность на пикселях этого класса"
    )
    pixel_count: int = Field(ge=0)


class BoundingBox(BaseModel):
    class_id: int
    class_name_ru: str
    class_name_en: str
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    x: int = Field(ge=0, description="Левая граница в пикселях исходного изображения")
    y: int = Field(ge=0, description="Верхняя граница в пикселях исходного изображения")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    x_norm: float = Field(ge=0, le=1)
    y_norm: float = Field(ge=0, le=1)
    width_norm: float = Field(gt=0, le=1)
    height_norm: float = Field(gt=0, le=1)
    area_percent: float = Field(ge=0, le=100, description="Площадь рамки относительно кадра, %")


class MaskImages(BaseModel):
    mask_data_url: str = Field(
        pattern=r"^data:image/png;base64,[A-Za-z0-9+/=]+$",
        description="Цветная маска классов (PNG, data URL)",
    )
    overlay_data_url: str = Field(
        pattern=r"^data:image/png;base64,[A-Za-z0-9+/=]+$",
        description="Наложение маски на изображение; рамки объектов уже отрисованы, если draw_boxes=true",
    )
    width: int
    height: int
    boxes_drawn: bool


class PredictionResult(BaseModel):
    task: str = "semantic_segmentation"
    dominant_class: ClassPrediction
    top_classes: list[ClassPrediction]
    classes: list[ClassPrediction]
    bboxes: list[BoundingBox]
    masks: MaskImages
    recommendations: list[str]
    sources: list[SourceInfo]


class PredictionResponse(BaseModel):
    request_id: str
    model: ModelUsedInfo
    timings_ms: TimingsMs
    input: InputInfo
    result: PredictionResult

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "request_id": "6f1c0f9e0d8e4d8a9f7b2c1d3e4f5a6b",
                "summary": "Смотрите полную схему в /docs",
            }
        }
    )
