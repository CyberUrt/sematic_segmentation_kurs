#!/usr/bin/env python3

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image


def make_jpeg(width: int, height: int, quality: int = 92) -> bytes:
    yy, xx = np.mgrid[0:height, 0:width]
    red = (xx * 255 / max(width - 1, 1)).astype(np.uint8)
    green = (yy * 255 / max(height - 1, 1)).astype(np.uint8)
    blue = ((xx + yy) * 127 / max(width + height - 2, 1)).astype(np.uint8)
    image = Image.fromarray(np.stack([red, green, blue], axis=-1).astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(p / 100.0 * len(ordered)) - 1
    return float(ordered[max(0, min(len(ordered) - 1, index))])


def parse_size(raw: str) -> tuple[int, int]:
    try:
        width_str, height_str = raw.lower().split("x", 1)
        width, height = int(width_str), int(height_str)
        if width < 32 or height < 32 or width * height > 16_000_000:
            raise ValueError
        return width, height
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Некорректный размер {raw!r}; ожидается ШИРИНАxВЫСОТА") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Бенчмарк /predict")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Базовый URL запущенного сервиса")
    parser.add_argument("--variant", default="fp32", choices=["fp32", "int8"])
    parser.add_argument("--sizes", default="480x360,1280x720", help="Список размеров через запятую, например 480x360,1280x720")
    parser.add_argument("--requests", type=int, default=20, help="Число измеряемых запросов на размер")
    parser.add_argument("--warmup", type=int, default=3, help="Число прогревочных запросов на размер")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output", help="Необязательный путь для сохранения результатов в JSON")
    args = parser.parse_args()

    if args.requests < 1 or args.warmup < 0:
        parser.error("--requests должен быть >= 1, --warmup >= 0")

    try:
        sizes = [parse_size(item.strip()) for item in args.sizes.split(",") if item.strip()]
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))
    if not sizes:
        parser.error("Не задано ни одного размера")

    base_url = args.url.rstrip("/")
    rows: list[dict[str, Any]] = []

    with httpx.Client(timeout=args.timeout) as client:
        try:
            health_response = client.get(f"{base_url}/health")
            health = health_response.json()
        except Exception as exc:
            print(f"[FAIL] Не удалось подключиться к {base_url}/health: {exc}", file=sys.stderr)
            return 2
        if health_response.status_code != 200 or not health.get("model_loaded"):
            print(f"[FAIL] Сервис не готов: HTTP {health_response.status_code}, body={health}", file=sys.stderr)
            return 2
        print(f"Сервис: {base_url} | модель: {health['model']['name']} {health['model']['version']} | вариант: {args.variant}")
        print(f"Прогрев: {args.warmup}, запросов на размер: {args.requests}\n")

        for width, height in sizes:
            payload = make_jpeg(width, height)
            files = {"file": (f"bench_{width}x{height}.jpg", payload, "image/jpeg")}
            data = {"model_variant": args.variant, "overlay_alpha": "0.55", "min_area_percent": "0.2", "draw_boxes": "true"}

            for _ in range(args.warmup):
                warm = client.post(f"{base_url}/predict", files=files, data=data)
                if warm.status_code != 200:
                    print(f"[FAIL] Прогрев {width}x{height}: HTTP {warm.status_code}: {warm.text[:500]}", file=sys.stderr)
                    return 2

            wall_ms: list[float] = []
            server_total_ms: list[float] = []
            inference_ms: list[float] = []
            preprocess_ms: list[float] = []
            postprocess_ms: list[float] = []

            for index in range(args.requests):
                started = time.perf_counter()
                response = client.post(f"{base_url}/predict", files=files, data=data)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if response.status_code != 200:
                    print(
                        f"[FAIL] Запрос {index + 1} ({width}x{height}): HTTP {response.status_code}: {response.text[:500]}",
                        file=sys.stderr,
                    )
                    return 2
                result = response.json()
                timings = result["timings_ms"]
                wall_ms.append(elapsed_ms)
                server_total_ms.append(float(timings["total_ms"]))
                inference_ms.append(float(timings["inference_ms"]))
                preprocess_ms.append(float(timings["preprocess_ms"]))
                postprocess_ms.append(float(timings["postprocess_ms"]))

            row = {
                "size": f"{width}x{height}",
                "variant": args.variant,
                "requests": args.requests,
                "wall_p50_ms": round(percentile(wall_ms, 50), 1),
                "wall_p95_ms": round(percentile(wall_ms, 95), 1),
                "wall_p99_ms": round(percentile(wall_ms, 99), 1),
                "wall_mean_ms": round(float(np.mean(wall_ms)), 1),
                "server_p50_ms": round(percentile(server_total_ms, 50), 1),
                "server_p95_ms": round(percentile(server_total_ms, 95), 1),
                "inference_p50_ms": round(percentile(inference_ms, 50), 1),
                "inference_p95_ms": round(percentile(inference_ms, 95), 1),
                "preprocess_p50_ms": round(percentile(preprocess_ms, 50), 1),
                "postprocess_p50_ms": round(percentile(postprocess_ms, 50), 1),
                "max_server_total_ms": round(max(server_total_ms), 1),
            }
            rows.append(row)

    print("| Размер | p50 HTTP, мс | p95 HTTP, мс | p99 HTTP, мс | p95 сервер, мс | p50 инференс, мс | p50 pre/post, мс |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['size']} | {row['wall_p50_ms']} | {row['wall_p95_ms']} | {row['wall_p99_ms']} | "
            f"{row['server_p95_ms']} | {row['inference_p50_ms']} | "
            f"{row['preprocess_p50_ms']} / {row['postprocess_p50_ms']} |"
        )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, ensure_ascii=False, indent=2)
        print(f"\nРезультаты сохранены: {args.output}")

    limit = 2000.0
    max_p95 = max(row["wall_p95_ms"] for row in rows)
    print(f"\nМаксимальный p95 HTTP: {max_p95:.1f} мс (лимит для fp32: {limit:.0f} мс)")
    if args.variant == "fp32" and max_p95 > limit:
        print("[FAIL] Требование p95 <= 2 с не выполнено.", file=sys.stderr)
        return 1
    print("[OK] Проверка завершена.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
