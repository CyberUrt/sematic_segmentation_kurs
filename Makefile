SHELL := /bin/bash

.PHONY: up down logs test bench metrics

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	pytest -q

bench:
	python scripts/benchmark.py --url http://127.0.0.1:8000 --variant fp32 --sizes 480x360,1280x720 --requests 20

metrics:
	curl -sS http://127.0.0.1:8000/metrics | head -40
