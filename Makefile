.PHONY: install test lint run loadtest smoke up down keys

install:
	pip install -e ".[dev,otel]"

lint:
	ruff check . && mypy app

test:
	pytest -q

run:
	uvicorn app.main:app --reload

loadtest:
	python -m loadtest.run --requests 3000 --concurrency 32 --out loadtest/results/latest.json

smoke:
	python -m loadtest.run --smoke --requests 1000 --concurrency 32 --min-rps 100

keys:
	python -m app.auth new --tenant acme --team search

up:
	docker compose up --build -d

down:
	docker compose down -v
