from __future__ import annotations

import time
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
)

REGISTRY = CollectorRegistry(auto_describe=True)
ProcessCollector(registry=REGISTRY)
GCCollector(registry=REGISTRY)
PlatformCollector(registry=REGISTRY)

_KNOWN_METHODS = frozenset({"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"})
_KNOWN_VARIANTS = frozenset({"fp32", "int8"})

LATENCY_BUCKETS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)

HTTP_REQUESTS_TOTAL = Counter(
    "roadseg_http_requests_total",
    "Количество HTTP-запросов к сервису",
    ["method", "route", "status"],
    registry=REGISTRY,
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "roadseg_http_request_duration_seconds",
    "Длительность обработки HTTP-запроса, секунды",
    ["method", "route"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
HTTP_REQUESTS_IN_FLIGHT = Gauge(
    "roadseg_http_requests_in_flight",
    "Количество HTTP-запросов, обрабатываемых в данный момент",
    registry=REGISTRY,
)

PREDICTIONS_TOTAL = Counter(
    "roadseg_predictions_total",
    "Количество запросов инференса /predict по варианту и исходу",
    ["variant", "outcome"],
    registry=REGISTRY,
)
PREDICTION_ERRORS_TOTAL = Counter(
    "roadseg_prediction_errors_total",
    "Количество ошибок /predict по машиночитаемому коду",
    ["code"],
    registry=REGISTRY,
)
PREDICTION_DURATION_SECONDS = Histogram(
    "roadseg_prediction_duration_seconds",
    "Полное время пайплайна инференса (preprocess + inference + postprocess), секунды",
    ["variant"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
PREPROCESS_DURATION_SECONDS = Histogram(
    "roadseg_preprocess_duration_seconds",
    "Время декодирования, масштабирования, кропа и нормализации, секунды",
    ["variant"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
INFERENCE_DURATION_SECONDS = Histogram(
    "roadseg_inference_duration_seconds",
    "Время вызова ONNX Runtime, секунды",
    ["variant"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
POSTPROCESS_DURATION_SECONDS = Histogram(
    "roadseg_postprocess_duration_seconds",
    "Время softmax, масок, рамок, PNG и рекомендаций, секунды",
    ["variant"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)
DOMINANT_CLASS_TOTAL = Counter(
    "roadseg_dominant_class_total",
    "Количество предсказаний по доминирующему классу сцены",
    ["class_id", "class_name"],
    registry=REGISTRY,
)
MODEL_LOADED = Gauge(
    "roadseg_model_loaded",
    "Загружен ли вариант модели (1 — да, 0 — нет)",
    ["variant"],
    registry=REGISTRY,
)
MODEL_INFO = Gauge(
    "roadseg_model_info",
    "Информация о модели (всегда 1)",
    ["version", "architecture", "default_variant"],
    registry=REGISTRY,
)
SERVICE_UPTIME_SECONDS = Gauge(
    "roadseg_service_uptime_seconds",
    "Время работы сервиса с момента запуска, секунды",
    registry=REGISTRY,
)


def _normalize_method(method: str) -> str:
    value = method.upper()
    return value if value in _KNOWN_METHODS else "OTHER"


def _normalize_variant(variant: str | None) -> str:
    return variant if variant in _KNOWN_VARIANTS else "unknown"


def observe_http_request(method: str, route: str, status_code: int, duration_seconds: float) -> None:

    method_label = _normalize_method(method)
    status_label = str(int(status_code))
    HTTP_REQUESTS_TOTAL.labels(method_label, route, status_label).inc()
    HTTP_REQUEST_DURATION_SECONDS.labels(method_label, route).observe(max(0.0, float(duration_seconds)))


def track_request_started() -> None:
    HTTP_REQUESTS_IN_FLIGHT.inc()


def track_request_finished() -> None:
    HTTP_REQUESTS_IN_FLIGHT.dec()


def observe_prediction_success(payload: dict[str, Any]) -> None:

    model = payload.get("model", {})
    variant = _normalize_variant(model.get("variant"))
    timings = payload.get("timings_ms", {})
    dominant = payload.get("result", {}).get("dominant_class", {})

    PREDICTIONS_TOTAL.labels(variant, "success").inc()
    PREDICTION_DURATION_SECONDS.labels(variant).observe(max(0.0, float(timings.get("total_ms", 0.0)) / 1000.0))
    PREPROCESS_DURATION_SECONDS.labels(variant).observe(
        max(0.0, float(timings.get("preprocess_ms", 0.0)) / 1000.0)
    )
    INFERENCE_DURATION_SECONDS.labels(variant).observe(
        max(0.0, float(timings.get("inference_ms", 0.0)) / 1000.0)
    )
    POSTPROCESS_DURATION_SECONDS.labels(variant).observe(
        max(0.0, float(timings.get("postprocess_ms", 0.0)) / 1000.0)
    )
    DOMINANT_CLASS_TOTAL.labels(
        str(dominant.get("id", "unknown")),
        str(dominant.get("name_en", "Unknown")),
    ).inc()


def observe_prediction_outcome(variant: str | None, outcome: str) -> None:
    PREDICTIONS_TOTAL.labels(_normalize_variant(variant), outcome).inc()


def observe_prediction_error(code: str) -> None:
    PREDICTION_ERRORS_TOTAL.labels(str(code)).inc()


def set_model_loaded(segmenter: Any | None) -> None:

    metadata = getattr(segmenter, "metadata", {}) if segmenter is not None else {}
    variants = getattr(segmenter, "variants", {}) if segmenter is not None else {}
    for variant in sorted(_KNOWN_VARIANTS):
        is_loaded = variant in variants
        MODEL_LOADED.labels(variant).set(1.0 if is_loaded else 0.0)

    if segmenter is not None:
        MODEL_INFO.labels(
            str(metadata.get("model_version", "unknown")),
            str(metadata.get("architecture", "unknown")),
            _normalize_variant(getattr(segmenter, "default_variant", None)),
        ).set(1.0)


def update_runtime_metrics(segmenter: Any | None, started_at: float | None) -> None:

    set_model_loaded(segmenter)
    if started_at is not None:
        SERVICE_UPTIME_SECONDS.set(max(0.0, time.monotonic() - float(started_at)))


def render_metrics() -> bytes:
    return generate_latest(REGISTRY)


__all__ = [
    "CONTENT_TYPE_LATEST",
    "REGISTRY",
    "observe_http_request",
    "track_request_started",
    "track_request_finished",
    "observe_prediction_success",
    "observe_prediction_outcome",
    "observe_prediction_error",
    "set_model_loaded",
    "update_runtime_metrics",
    "render_metrics",
]
