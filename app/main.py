from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, Form, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from . import metrics as metrics_module
from .classes import SOURCES, TEST_METRICS, classes_as_dicts
from .config import Settings
from .errors import AppError, error_body
from .inference import DEFAULT_METADATA, Segmenter, load_segmenter
from .logging_config import configure_logging
from .schemas import (
    ErrorResponse,
    HealthResponse,
    InfoResponse,
    PredictionResponse,
)

logger = logging.getLogger("app.main")

REQUEST_ID_HEADER = "X-Request-ID"
API_DESCRIPTION = (
    "Семантическая сегментация дорожной сцены (CamVid, 11 классов) через ONNX Runtime. "
    "Загрузите изображение в поле `file`; необязательные параметры формы управляют "
    "вариантом модели, прозрачностью наложения, порогом площади рамок и их отрисовкой."
)


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    if isinstance(value, str) and value:
        return value
    value = uuid.uuid4().hex
    request.state.request_id = value
    return value


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    if request.url.path.startswith("/static/"):
        return "/static"
    return "unmatched"


def _validation_details(exc: RequestValidationError) -> tuple[str, list[dict[str, str]]]:
    details: list[dict[str, str]] = []
    message = "Проверьте корректность параметров запроса."
    seen: set[tuple[str, str]] = set()

    for error in exc.errors():
        loc = tuple(error.get("loc", ()))
        field = ".".join(str(part) for part in loc if part not in {"body", "query", "path"})
        err_type = str(error.get("type", ""))
        if field == "file" and err_type in {"missing", "value_error"}:
            text = "Загрузите изображение в поле file (JPEG, PNG, WebP или BMP)."
            message = "Не передан файл изображения. Загрузите изображение в поле file."
        elif field == "overlay_alpha":
            text = "Укажите число от 0 до 1 (например, 0.55)."
            message = "Параметр overlay_alpha должен быть числом от 0 до 1."
        elif field == "min_area_percent":
            text = "Укажите число от 0 до 100 (например, 0.2)."
            message = "Параметр min_area_percent должен быть числом от 0 до 100."
        elif field == "model_variant":
            text = "Допустимые значения: fp32 или int8."
            message = "Параметр model_variant должен быть fp32 или int8."
        elif field == "draw_boxes":
            text = "Допустимые значения: true или false."
            message = "Параметр draw_boxes должен быть true или false."
        else:
            text = "Поле отсутствует или имеет недопустимое значение."
            if not field:
                field = "body"

        key = (field or "body", text)
        if key not in seen:
            seen.add(key)
            details.append({"field": field or "body", "message": text})

    return message, details


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.started_at = time.monotonic()
        application.state.started_wall = datetime.now(timezone.utc)
        logger.info(
            "service_starting",
            extra={
                "event": "service_starting",
                "extra_fields": {
                    "service": settings.service_name,
                    "version": settings.service_version,
                    "model_dir": str(settings.model_dir),
                    "default_variant": settings.default_variant,
                },
            },
        )
        segmenter = load_segmenter(settings)
        application.state.segmenter = segmenter
        metrics_module.set_model_loaded(segmenter)
        if segmenter.loaded:
            logger.info(
                "service_started",
                extra={
                    "event": "service_started",
                    "extra_fields": {
                        "model_version": segmenter.metadata.get("model_version"),
                        "variants": sorted(segmenter.variants.keys()),
                        "default_variant": segmenter.default_variant,
                        "onnxruntime": segmenter.ort_version,
                        "providers": segmenter.providers,
                    },
                },
            )
        else:
            logger.error(
                "service_degraded",
                extra={
                    "event": "service_degraded",
                    "extra_fields": {"reason": "no_model_variants_loaded"},
                },
            )
        try:
            yield
        finally:
            logger.info("service_stopped", extra={"event": "service_stopped"})

    application = FastAPI(
        title="CamVid Road Scene Segmentation API",
        description=API_DESCRIPTION,
        version=settings.service_version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )
    application.state.settings = settings

    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        metrics_module.track_request_started()
        response: Response

        declared_length = request.headers.get("content-length")
        too_large_by_header = False
        if request.method == "POST" and request.url.path == "/predict" and declared_length:
            try:
                too_large_by_header = int(declared_length) > settings.max_upload_bytes + 1024 * 1024
            except ValueError:
                too_large_by_header = False

        if too_large_by_header:
            response = JSONResponse(
                status_code=413,
                content=error_body(
                    "FILE_TOO_LARGE",
                    f"Размер файла превышает допустимый лимит {settings.max_upload_mb:g} МБ.",
                    request_id=request_id,
                ),
            )
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception(
                    "unhandled_request_error",
                    extra={
                        "event": "unhandled_request_error",
                        "extra_fields": {
                            "request_id": request_id,
                            "method": request.method,
                            "route": _route_label(request),
                        },
                    },
                )
                response = JSONResponse(
                    status_code=500,
                    content=error_body(
                        "INTERNAL_ERROR",
                        "Внутренняя ошибка сервера. Повторите запрос позже; идентификатор запроса указан в ответе.",
                        request_id=request_id,
                    ),
                )

        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path in {"/predict", "/health", "/metrics"} or request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")

        route_label = _route_label(request)
        if route_label == "/predict" and response.status_code >= 400:
            log_fields_now = getattr(request.state, "log_fields", None)
            variant_now = log_fields_now.get("model_variant") if isinstance(log_fields_now, dict) else None
            metrics_module.observe_prediction_outcome(variant_now, "error")
            if too_large_by_header:
                metrics_module.observe_prediction_error("FILE_TOO_LARGE")

        metrics_module.observe_http_request(
            request.method,
            route_label,
            response.status_code,
            duration_ms / 1000.0,
        )
        metrics_module.track_request_finished()

        fields: dict[str, Any] = {
            "request_id": request_id,
            "method": request.method,
            "route": _route_label(request),
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        }
        extra_fields = getattr(request.state, "log_fields", None)
        if isinstance(extra_fields, dict):
            fields.update(extra_fields)
        try:
            logger.info("http_request", extra={"event": "http_request", "extra_fields": fields})
        except Exception:
            pass
        return response

    @application.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        request_id = _request_id(request)
        log_level = logging.WARNING if exc.status_code < 500 else logging.ERROR
        if _route_label(request) == "/predict":
            metrics_module.observe_prediction_error(exc.code)
        logger.log(
            log_level,
            "app_error",
            extra={
                "event": "app_error",
                "extra_fields": {
                    "request_id": request_id,
                    "code": exc.code,
                    "status_code": exc.status_code,
                    "route": _route_label(request),
                },
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.code, exc.message, request_id=request_id, details=exc.details),
            headers=exc.headers,
        )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = _request_id(request)
        message, details = _validation_details(exc)
        if _route_label(request) == "/predict":
            metrics_module.observe_prediction_error("VALIDATION_ERROR")
        logger.warning(
            "validation_error",
            extra={
                "event": "validation_error",
                "extra_fields": {
                    "request_id": request_id,
                    "route": _route_label(request),
                    "fields": [item["field"] for item in details],
                },
            },
        )
        return JSONResponse(
            status_code=422,
            content=error_body("VALIDATION_ERROR", message, request_id=request_id, details=details),
        )

    @application.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        request_id = _request_id(request)
        if exc.status_code == 404:
            code, message = "NOT_FOUND", "Запрашиваемый ресурс не найден."
        elif exc.status_code == 405:
            code, message = "METHOD_NOT_ALLOWED", "Метод не поддерживается для этого ресурса."
        else:
            code, message = f"HTTP_{exc.status_code}", f"Ошибка HTTP {exc.status_code}."
        if _route_label(request) == "/predict":
            metrics_module.observe_prediction_error(code)
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(code, message, request_id=request_id),
            headers=exc.headers,
        )

    @application.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = _request_id(request)
        if _route_label(request) == "/predict":
            metrics_module.observe_prediction_error("INTERNAL_ERROR")
        logger.exception(
            "unhandled_error",
            extra={
                "event": "unhandled_error",
                "extra_fields": {"request_id": request_id, "route": _route_label(request)},
            },
        )
        return JSONResponse(
            status_code=500,
            content=error_body(
                "INTERNAL_ERROR",
                "Внутренняя ошибка сервера. Повторите запрос позже; идентификатор запроса указан в ответе.",
                request_id=request_id,
            ),
        )

    @application.get("/health", response_model=HealthResponse, tags=["system"], summary="Состояние сервиса")
    async def health(request: Request, response: Response) -> dict[str, Any]:
        seg: Segmenter | None = getattr(request.app.state, "segmenter", None)
        if seg is not None:
            model_health = seg.model_health()
            runtime: dict[str, Any] = {
                "onnxruntime": seg.ort_version,
                "providers": seg.providers,
                "intra_op_threads": seg.intra_op_threads,
            }
        else:
            model_health = _unavailable_model_health()
            runtime = {"onnxruntime": None, "providers": [], "intra_op_threads": settings.ort_intra_op_threads}
        loaded = bool(model_health.get("loaded"))
        if not loaded:
            response.status_code = 503
        started_at = getattr(request.app.state, "started_at", time.monotonic())
        return {
            "status": "ok" if loaded else "degraded",
            "service": settings.service_name,
            "version": settings.service_version,
            "model_loaded": loaded,
            "model": model_health,
            "runtime": runtime,
            "uptime_s": round(max(0.0, time.monotonic() - started_at), 3),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }

    @application.get("/api/info", response_model=InfoResponse, tags=["system"], summary="Модель, классы и лимиты")
    async def api_info(request: Request) -> dict[str, Any]:
        seg: Segmenter | None = getattr(request.app.state, "segmenter", None)
        model_health = seg.model_health() if seg is not None else _unavailable_model_health()
        test_metrics: dict[str, Any] = {"split": "test (233 кадра CamVid)"}
        if seg is not None:
            configured = seg.metadata.get("test_metrics", {})
            if isinstance(configured, dict) and isinstance(configured.get("split"), str):
                test_metrics["split"] = configured["split"]
        test_metrics.update({key: float(value) for key, value in TEST_METRICS.items()})
        return {
            "service": settings.service_name,
            "version": settings.service_version,
            "model": model_health,
            "classes": classes_as_dicts(),
            "limits": {
                "max_upload_mb": settings.max_upload_mb,
                "max_image_pixels": settings.max_image_pixels,
                "min_image_side": settings.min_image_side,
                "max_aspect_ratio": settings.max_aspect_ratio,
                "allowed_formats": list(settings.allowed_formats),
            },
            "metrics": test_metrics,
            "sources": [dict(source) for source in SOURCES],
        }

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["inference"],
        summary="Сегментация дорожной сцены",
        responses={
            413: {"model": ErrorResponse, "description": "Файл больше допустимого лимита"},
            415: {"model": ErrorResponse, "description": "Формат изображения не поддерживается"},
            422: {"model": ErrorResponse, "description": "Ошибка валидации входных данных"},
            500: {"model": ErrorResponse, "description": "Ошибка инференса"},
            503: {"model": ErrorResponse, "description": "Модель недоступна"},
        },
    )
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Изображение: JPEG, PNG, WebP или BMP"),
        model_variant: str | None = Form(
            default=None,
            description="Вариант модели: fp32 (по умолчанию, быстрее) или int8 (компактнее)",
        ),
        overlay_alpha: float = Form(default=0.55, ge=0.0, le=1.0, description="Прозрачность маски на наложении, 0..1"),
        min_area_percent: float = Form(
            default=0.2,
            ge=0.0,
            le=100.0,
            description="Минимальная доля пикселей класса для рамки, %",
        ),
        draw_boxes: bool = Form(default=True, description="Рисовать рамки объектных классов на наложении"),
    ) -> dict[str, Any]:
        request_id = _request_id(request)
        seg: Segmenter | None = getattr(request.app.state, "segmenter", None)
        request.state.log_fields = {
            "model_variant": (model_variant or (seg.default_variant if seg else settings.default_variant)),
            "overlay_alpha": overlay_alpha,
            "min_area_percent": min_area_percent,
            "draw_boxes": draw_boxes,
        }

        data = await file.read(settings.max_upload_bytes + 1)
        await file.close()

        if seg is None or not seg.loaded:
            raise AppError(
                503,
                "MODEL_UNAVAILABLE",
                "Модель не загружена на сервере. Проверьте каталог MODEL_DIR и перезапустите сервис.",
            )

        payload = await run_in_threadpool(
            seg.predict,
            data,
            settings=settings,
            variant=model_variant or None,
            overlay_alpha=overlay_alpha,
            min_area_percent=min_area_percent,
            draw_boxes=draw_boxes,
        )

        payload["request_id"] = request_id
        timings = payload["timings_ms"]
        input_info = payload["input"]
        request.state.log_fields.update(
            {
                "variant": payload["model"]["variant"],
                "input_bytes": input_info["bytes"],
                "input_width": input_info["width"],
                "input_height": input_info["height"],
                "inference_ms": timings["inference_ms"],
                "total_ms": timings["total_ms"],
                "dominant_class": payload["result"]["dominant_class"]["id"],
            }
        )
        logger.info(
            "inference_completed",
            extra={
                "event": "inference_completed",
                "extra_fields": {
                    "request_id": request_id,
                    "variant": payload["model"]["variant"],
                    "input_bytes": input_info["bytes"],
                    "input_width": input_info["width"],
                    "input_height": input_info["height"],
                    "preprocess_ms": timings["preprocess_ms"],
                    "inference_ms": timings["inference_ms"],
                    "postprocess_ms": timings["postprocess_ms"],
                    "total_ms": timings["total_ms"],
                    "dominant_class": payload["result"]["dominant_class"]["id"],
                },
            },
        )
        metrics_module.observe_prediction_success(payload)
        return payload

    @application.get("/metrics", include_in_schema=False)
    async def metrics_endpoint(request: Request) -> Response:
        seg: Segmenter | None = getattr(request.app.state, "segmenter", None)
        metrics_module.update_runtime_metrics(
            seg,
            getattr(request.app.state, "started_at", None),
        )
        return Response(
            content=metrics_module.render_metrics(),
            media_type=metrics_module.CONTENT_TYPE_LATEST,
        )

    static_dir: Path = settings.static_dir
    if static_dir.is_dir():
        application.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @application.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = static_dir / "index.html"
        if not index_path.is_file():
            raise AppError(404, "NOT_FOUND", "Веб-интерфейс не найден на сервере.")
        response = FileResponse(index_path, media_type="text/html; charset=utf-8")
        response.headers["Cache-Control"] = "no-cache"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
            "form-action 'self'; frame-ancestors 'none'"
        )
        return response

    @application.get("/favicon.svg", include_in_schema=False)
    async def favicon() -> FileResponse:
        icon_path = static_dir / "favicon.svg"
        if not icon_path.is_file():
            raise AppError(404, "NOT_FOUND", "Файл не найден.")
        return FileResponse(icon_path, media_type="image/svg+xml")

    return application


def _unavailable_model_health() -> dict[str, Any]:
    variants = []
    for name in ("fp32", "int8"):
        cfg = DEFAULT_METADATA["variants"][name]
        variants.append(
            {
                "name": name,
                "available": False,
                "precision": cfg["precision"],
                "size_mb": None,
                "sha256": None,
                "description": cfg["description"],
            }
        )
    return {
        "name": DEFAULT_METADATA["model_name"],
        "version": DEFAULT_METADATA["model_version"],
        "architecture": DEFAULT_METADATA["architecture"],
        "encoder": DEFAULT_METADATA["encoder"],
        "dataset": DEFAULT_METADATA["dataset"],
        "loaded": False,
        "default_variant": "fp32",
        "input_width": 480,
        "input_height": 352,
        "opset": int(DEFAULT_METADATA["opset"]),
        "variants": variants,
    }


app = create_app()
