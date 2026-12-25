# RoadSeg — семантическая сегментация дорожной сцены

Учебный ML-сервис попиксельной сегментации дорожных сцен на **11 классов CamVid** (небо, здание, столб, дорога, тротуар, дерево, дорожный знак, ограждение, автомобиль, пешеход, велосипедист).

**Итоговая модель:** FPN (MobileNetV2), 4,22 млн параметров, вход `3×352×480`, выход `11×352×480`, экспорт в **ONNX opset 17** с динамической осью batch. Инференс — только через **ONNX Runtime (CPU)**, backend — **FastAPI + Pydantic**, интерфейс — статический HTML/CSS/JS без сборки и внешних CDN, развёртывание — **Docker Compose**, мониторинг — **Prometheus + Grafana**.

| Метрика на test (233 кадра) | Значение |
|---|---:|
| mIoU | **64,42 %** |
| Pixel Accuracy | **90,86 %** |
| Rare Dice (SignSymbol / Pedestrian / Bicyclist) | **65,87 %** |
| Dice SignSymbol / Pedestrian / Bicyclist | 57,14 / 68,75 / 71,72 % |
| ECE калибровки | 0,0314 |
| Эквивалентность PyTorch ↔ ONNX (max abs) | logits 5,61·10⁻⁵; probs 1,26·10⁻⁵ |
| Размер FP32 / INT8 | 17,271 МБ / 4,642 МБ |
| Latency CPU FP32, B=1 | p50 138,7 мс / p95 144,0 мс |
| HTTP `/predict` p95 (480×360 / 1280×720) | 241,1 мс / 334,4 мс |
| Автотесты | **45 passed** |

## Автор

- **Автор:** Гиматдинов И. Р., группа ПМ-1-23, КГЭУ, кафедра «Цифровые системы и модели».
- **Дисциплина:** «Инженерия систем искусственного интеллекта», курсовая работа, 2026.
- **Научный руководитель:** доцент Абдуллин А. И.
- **Репозиторий:** <https://github.com/CyberUrt/sematic_segmentation_kurs>

## Возможности

- Загрузка изображений JPEG, PNG, WebP и BMP через веб-интерфейс или `POST /predict`.
- Цветная маска классов, наложение на кадр, рамки объектов, доли классов с 95 % ДИ (по 48 тайлам 8×6) и рекомендации.
- Два варианта модели: FP32 по умолчанию (быстрее на CPU) и компактный INT8 (4,64 МБ; на CPU медленнее FP32).
- Валидация файла по содержимому, ограничения размера/разрешения/соотношения сторон, единый JSON-формат ошибок с `request_id`.
- JSON-логи без IP, имён файлов и содержимого запросов; Uvicorn access-log отключён.
- Метрики Prometheus, готовый дашборд Grafana (17 панелей) и 6 правил алертинга.
- 45 автотестов, включая реальный инференс FP32/INT8, p95 < 2 с, обработку битых входов и отсутствие PII в логах.

## Стек

- Python 3.11, FastAPI, Pydantic, Uvicorn
- ONNX Runtime, NumPy, Pillow
- Prometheus, Grafana
- Docker, Docker Compose
- pytest, httpx
- Обучение: PyTorch, `segmentation-models-pytorch`, Albumentations, ONNX (см. ноутбук и `requirements-dev.txt`)

## Быстрый старт: Docker Compose

Требования: Docker Engine 24+ и Docker Compose v2.

```bash
git clone https://github.com/CyberUrt/sematic_segmentation_kurs.git
cd sematic_segmentation_kurs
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
| GET | `/health` | состояние сервиса и модели (200 ok / 503 degraded) |
| GET | `/api/info` | классы, лимиты, метрики, источники |
| POST | `/predict` | сегментация изображения (multipart/form-data) |
| GET | `/metrics` | метрики Prometheus |
| GET | `/docs` | Swagger UI |

Пример запроса:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -F "file=@data/camvid/test/0001TP_008550.png" \
  -F "model_variant=fp32" \
  -F "overlay_alpha=0.55" \
  -F "min_area_percent=0.2" \
  -F "draw_boxes=true" \
  -o result.json
```

Параметры формы `/predict`: `file`, `model_variant` (`fp32` или `int8`), `overlay_alpha` (0…1), `min_area_percent` (0…100), `draw_boxes` (true/false). В ответе: `request_id`, `model` (версия, вариант, SHA-256, opset, runtime), `timings_ms`, `input`, `result` (dominant_class, top_classes, classes с 95 % ДИ, bboxes, masks, recommendations, sources).

## Конфигурация

Переменные окружения описаны в `.env.example` и имеют безопасные значения по умолчанию. Основные: `MODEL_VARIANT`, `ORT_INTRA_OP_THREADS`, `MAX_UPLOAD_MB`, `MAX_IMAGE_PIXELS`, `MIN_IMAGE_SIDE`, `MAX_ASPECT_RATIO`, `VISUALIZATION_MAX_SIDE`, `LOG_LEVEL`, `PROMETHEUS_PORT`, `GRAFANA_PORT`.

Файл `.env` исключён из Git. Секреты и API-ключи проекту не требуются.

## Обучение и воспроизводимость

Полный пайплайн обучения и оценки находится в `notebooks/model_training.ipynb` (Google Colab / GPU NVIDIA Tesla T4; ячейки 0–13 — EDA, подготовка данных, четыре эксперимента, метрики, анализ ошибок и Grad-CAM; ячейки 14–20 — экспорт ONNX, проверка эквивалентности и latency).

- **Данные:** CamVid / SegNet-Tutorial, 701 кадр, разбиение по видеопоследовательностям **367 train / 101 val / 233 test**, без утечки соседних кадров. Полные сплиты скачиваются ноутбуком; в репозитории — 50 test-пар, 10 train- и 5 val-пар для демонстрации.
- **Эксперименты:** baseline U-Net (MobileNetV2) — mIoU 60,06 %; FPN (MobileNetV2, итог) — 64,42 %; DeepLabV3+ (CE) — 60,88 %; DeepLabV3+ (MFB+Dice) — 61,25 %. Суммарное время обучения ≈0,38 GPU-ч.
- **Параметры обучения:** seed 42, AdamW, lr=1e-3, weight_decay=1e-4, CosineAnnealingLR, batch 8, 25 эпох, early stopping patience 7; конфигурация и скрипт экспорта в ONNX приведены в ноутбуке.
- Готовые ONNX-модели и метаданные лежат в `models/`; веса PyTorch (`*.pt`) в репозиторий не добавляются из-за размера.

## Тесты и бенчмарк

```bash
pip install -r requirements-dev.txt
pytest -q
```

Ожидаемый результат: `45 passed`.

Бенчмарк (запустить сервис и выполнить):

```bash
python scripts/benchmark.py --url http://127.0.0.1:8000 --variant fp32 --sizes 480x360,1280x720 --requests 20
```

Фактические результаты на CPU AMD Ryzen 3 4300U (4 ядра, 8 ГБ RAM, ORT 1.32, 2 потока): HTTP p95 241,1 мс (480×360) и 334,4 мс (1280×720); прямой ONNX FP32 B=1 p50 138,7 мс. Требование p95 ≤ 2 с выполнено.

## Мониторинг

- `GET /metrics` — 13 метрик приложения и стандартные process/GC/python-метрики.
- `monitoring/prometheus.yml` — scrape каждые 5 секунд.
- `monitoring/alerts.yml` — алерты доступности, ошибок, p95 и загрузки модели.
- `monitoring/grafana/` — автоматический провижининг datasource и дашборда из 17 панелей.

## Экономика (кратко)

Профиль: 200 000 инференсов/год, пик 5 RPS, CPU-инференс, горизонт 3 года, цены на 15.03.2026 (DNS.ru, Regard.ru, Selectel, Яндекс Облако, hh.ru):

- **CAPEX:** 225 000 руб. (сервер 145 000, периферия 45 000, NAS/сеть 35 000, лицензии 0, GPU 0).
- **OPEX:** 439 562 руб./год (включая амортизацию 75 000, электроэнергию 15 330, обслуживание 18 000, сопровождение 281 232, интернет/backup 48 000, обучение 2 000).
- **TCO за 3 года:** 1 543 686 руб.; **себестоимость инференса:** ≈2,20 руб./запрос.
- **Сравнение:** облачный API 2,50 руб./запрос — 500 000 руб./год; точка безубыточности локального варианта ≈172 319 запросов/год; облачная ВМ 8 vCPU/32 ГБ + storage ≈180 000 руб./год.
- **Эффект (условно 5 руб./изображение):** ΔProfit ≈560 438 руб./год, Payback ≈0,40 года (~4,8 мес), ROI₃ ≈8,9 %. Чувствительность и источники цен приведены в экономической таблице из комплекта курсовой работы.

## Данные

В репозитории:

- `data/camvid/` — 50 тестовых пар и 10 train + 5 val пар изображений CamVid с масками; манифесты с URL и SHA-256.
- `data/moscow_roads/` — 10 фотографий для качественной проверки domain shift (включая ночной кадр).
- Полные сплиты CamVid и дополнительные датасеты описаны в `data/README.md`.
- CamVid распространяется для некоммерческого исследовательского и образовательного использования (Brostow et al., 2008); при использовании указывайте авторство и источник.

## Известные ограничения

- mIoU 64,42 % немного ниже целевого порога 65 %; редкие и тонкие классы (`Pole` 18,58 %, `SignSymbol` 40,00 %, `Fence` 38,08 %) сегментируются ненадёжно.
- Обучение и оценка — дневные городские сцены CamVid (Великобритания); ночные, зимние и российские сцены дают domain shift.
- Модель не является сертифицированным компонентом безопасности; не использовать как единственный источник решений для навигации/ADAS.
- INT8-вариант компактнее, но на CPU медленнее FP32 из-за dynamic quantization без QDQ/VNNI-ускорения.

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

## Политика использования генеративного ИИ

Инструменты ИИ применялись как вспомогательный инструмент для структурирования текста, оформления отчёта/презентации и проверки кода. Все расчёты, метрики и код проверены автором; сгенерированные фрагменты адаптированы и протестированы в репозитории. Студент понимает и может объяснить каждый блок архитектуры, функции потерь, экспорта и экономических расчётов.

## Источники

- CamVid / SegNet-Tutorial: <https://github.com/alexgkendall/SegNet-Tutorial>
- Brostow et al., Segmentation and Recognition Using Structure from Motion Point Clouds (CamVid), ECCV 2008
- FPN: <https://arxiv.org/abs/1612.03144>
- MobileNetV2: <https://arxiv.org/abs/1801.04381>
- ONNX: <https://onnx.ai/>; ONNX Runtime: <https://onnxruntime.ai/docs/>
- FastAPI: <https://fastapi.tiangolo.com/>; Pydantic: <https://docs.pydantic.dev/>
- Docker: <https://docs.docker.com/>
- Prometheus: <https://prometheus.io/docs/>; Grafana: <https://grafana.com/docs/>
