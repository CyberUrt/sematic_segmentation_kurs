# RoadSeg - семантическая сегментация дорожной сцены

Учебный ML-сервис для сегментации дорожных сцен на 11 классов датасета CamVid: небо, здание, столб, дорога, тротуар, дерево, дорожный знак, ограждение, автомобиль, пешеход, велосипедист.

Модель FPN MobileNetV2 экспортирована в ONNX и работает на CPU через ONNX Runtime. Backend - FastAPI, интерфейс - статический HTML/CSS/JS без сборки и внешних CDN. Развёртывание - Docker Compose, мониторинг - Prometheus и Grafana.

## Возможности

- Загрузка изображений JPEG, PNG, WebP и BMP через веб-интерфейс или `POST /predict`.
- Цветная маска классов, наложение на кадр, рамки объектов, доли классов с 95% ДИ и рекомендации.
- Два варианта модели: FP32 по умолчанию и компактный INT8.
- Валидация файла по содержимому, ограничения размера и разрешения, единый JSON-формат ошибок.
- JSON-логи без IP, имён файлов и содержимого запросов.
- Метрики Prometheus, готовый дашборд Grafana и 6 правил алертинга.
- 45 автотестов, включая проверку реального инференса FP32/INT8 и p95 < 2 с.

## Стек

- Python 3.11, FastAPI, Pydantic, Uvicorn
- ONNX Runtime, NumPy, Pillow
- Prometheus, Grafana
- Docker, Docker Compose
- pytest, httpx

## Быстрый старт: Docker Compose

Требования: Docker Engine 24+ и Docker Compose v2.

```bash
git clone <url-репозитория>
cd <repo>
cp .env.example .env
docker compose up --build -d
docker compose ps
```

Или через Makefile:

```bash
make up
make logs
make down
```

После запуска:

| Сервис | Адрес | Назначение |
|---|---|---|
| RoadSeg | http://127.0.0.1:8000/ | веб-интерфейс |
| Swagger UI | http://127.0.0.1:8000/docs | документация API |
| Health | http://127.0.0.1:8000/health | состояние сервиса и модели |
| Prometheus | http://127.0.0.1:9090/ | сбор метрик и алерты |
| Grafana | http://127.0.0.1:3000/ | дашборд RoadSeg |

При первом входе в Grafana используйте стандартный вход образа Grafana и сразу смените пароль в профиле. Логины и пароли в репозитории не хранятся.

Остановить стек:

```bash
docker compose down
```

## Локальный запуск

Нужен Python 3.11.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Windows:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.lock.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

## API

| Метод | Путь | Описание |
|---|---|---|
| GET | `/` | веб-интерфейс |
| GET | `/health` | состояние сервиса и модели |
| GET | `/api/info` | классы, лимиты, метрики, источники |
| POST | `/predict` | сегментация изображения |
| GET | `/metrics` | метрики Prometheus |
| GET | `/docs` | Swagger UI |

Пример запроса:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -F "file=@data/camvid/test/0001TP_008550.png" \
  -F "model_variant=fp32" \
  -o result.json
```

Параметры формы `/predict`: `file`, `model_variant` (`fp32` или `int8`), `overlay_alpha` (0…1), `min_area_percent` (0…100), `draw_boxes` (true/false).

## Конфигурация

Переменные окружения описаны в `.env.example` и имеют безопасные значения по умолчанию. Основные: `MODEL_VARIANT`, `ORT_INTRA_OP_THREADS`, `MAX_UPLOAD_MB`, `MAX_IMAGE_PIXELS`, `MIN_IMAGE_SIDE`, `MAX_ASPECT_RATIO`, `VISUALIZATION_MAX_SIDE`, `LOG_LEVEL`, `PROMETHEUS_PORT`, `GRAFANA_PORT`.

Файл `.env` исключён из Git. Секреты и API-ключи проекту не требуются.

## Тесты

```bash
pip install -r requirements-dev.txt
pytest -q
```

Ожидаемый результат: `45 passed`.

Бенчмарк:

```bash
python scripts/benchmark.py --url http://127.0.0.1:8000 --variant fp32 --sizes 480x360,1280x720 --requests 20
```

## Мониторинг

- `GET /metrics` - 13 метрик приложения и стандартные process/GC/python-метрики.
- `monitoring/prometheus.yml` - scrape каждые 5 секунд.
- `monitoring/alerts.yml` - алерты доступности, ошибок, p95 и загрузки модели.
- `monitoring/grafana/` - автоматический провижининг datasource и дашборда из 17 панелей.

## Данные

В репозитории:

- `data/camvid/` - 50 тестовых пар и 10 train + 5 val пар изображений CamVid с масками.
- `data/moscow_roads/` - 10 фотографий для проверки domain shift.

Полные сплиты CamVid и дополнительные датасеты описаны в `data/README.md`.

## Структура проекта

```text
.
├─ app/                  FastAPI, инференс, метрики, статический UI
├─ models/               ONNX-модели FP32/INT8 и model_metadata.json
├─ monitoring/           Prometheus, алерты, провижининг Grafana
├─ notebooks/            ноутбук обучения и экспорта модели
├─ tests/                45 автотестов
├─ scripts/benchmark.py  HTTP-бенчмарк
├─ data/                 примеры данных и манифесты
├─ Dockerfile
├─ docker-compose.yml
├─ requirements.txt
├─ requirements.lock.txt
└─ README.md
```

## Источники

- CamVid / SegNet-Tutorial: https://github.com/alexgkendall/SegNet-Tutorial
- FPN: https://arxiv.org/abs/1612.03144
- ONNX Runtime: https://onnxruntime.ai/docs/
- FastAPI: https://fastapi.tiangolo.com/
- Prometheus: https://prometheus.io/docs/
- Grafana: https://grafana.com/docs/
