from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value is not None and value.strip() else default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Переменная окружения {name} должна быть числом, получено: {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Переменная окружения {name} должна быть целым числом, получено: {raw!r}") from exc


@dataclass(frozen=True, slots=True)
class Settings:
    model_dir: Path = PROJECT_ROOT / "models"
    static_dir: Path = APP_DIR / "static"
    default_variant: str = "fp32"
    max_upload_mb: float = 10.0
    max_image_pixels: int = 16_000_000
    min_image_side: int = 32
    max_aspect_ratio: float = 6.0
    ort_intra_op_threads: int = 2
    visualization_max_side: int = 1280
    log_level: str = "INFO"
    service_name: str = "camvid-segmentation-api"
    service_version: str = "1.0.0"
    allowed_formats: tuple[str, ...] = ("JPEG", "PNG", "WEBP", "BMP")

    def __post_init__(self) -> None:
        if self.default_variant not in {"fp32", "int8"}:
            raise ValueError("MODEL_VARIANT должен быть 'fp32' или 'int8'")
        if self.max_upload_mb <= 0:
            raise ValueError("MAX_UPLOAD_MB должен быть больше 0")
        if self.max_image_pixels < 352 * 480:
            raise ValueError("MAX_IMAGE_PIXELS должен быть не меньше 352*480")
        if self.min_image_side < 16:
            raise ValueError("MIN_IMAGE_SIDE должен быть не меньше 16")
        if self.max_aspect_ratio < 1:
            raise ValueError("MAX_ASPECT_RATIO должен быть не меньше 1")
        if self.ort_intra_op_threads < 1:
            raise ValueError("ORT_INTRA_OP_THREADS должен быть не меньше 1")
        if self.visualization_max_side < 320:
            raise ValueError("VISUALIZATION_MAX_SIDE должен быть не меньше 320")

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(cls) -> "Settings":
        model_dir_raw = _env_str("MODEL_DIR", str(PROJECT_ROOT / "models"))
        model_dir = Path(model_dir_raw)
        if not model_dir.is_absolute():
            model_dir = (PROJECT_ROOT / model_dir).resolve()

        log_level = _env_str("LOG_LEVEL", "INFO").upper()
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            log_level = "INFO"

        return cls(
            model_dir=model_dir,
            default_variant=_env_str("MODEL_VARIANT", "fp32"),
            max_upload_mb=_env_float("MAX_UPLOAD_MB", 10.0),
            max_image_pixels=_env_int("MAX_IMAGE_PIXELS", 16_000_000),
            min_image_side=_env_int("MIN_IMAGE_SIDE", 32),
            max_aspect_ratio=_env_float("MAX_ASPECT_RATIO", 6.0),
            ort_intra_op_threads=_env_int("ORT_INTRA_OP_THREADS", 2),
            visualization_max_side=_env_int("VISUALIZATION_MAX_SIDE", 1280),
            log_level=log_level,
        )
