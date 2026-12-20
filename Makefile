VENV_BIN := $(shell if [ -d .venv/bin ]; then echo .venv/bin/; else echo ""; fi)
PYTHON := $(VENV_BIN)python
RUFF := $(VENV_BIN)ruff
MYPY := $(VENV_BIN)mypy
PYTEST := $(VENV_BIN)pytest
UVICORN := $(VENV_BIN)uvicorn

.PHONY: lint format typecheck test verify run up down bootstrap

lint:
	$(RUFF) check src tests feature_repo
	$(RUFF) format --check src tests feature_repo

format:
	$(RUFF) check --fix src tests feature_repo
	$(RUFF) format src tests feature_repo

typecheck:
	$(MYPY) --strict src

test:
	$(PYTEST)

verify: lint typecheck test

run:
	$(UVICORN) platform_api.main:app --host 0.0.0.0 --port 8000 --reload

up:
	docker compose up -d --build

down:
	docker compose down

bootstrap:
	$(PYTHON) -c "from pathlib import Path; from mlops.feature_store import bootstrap_feature_store; from mlops.data_gen import generate_predictive_maintenance_dataset; from mlops.train_sklearn import train_sklearn_pipeline; bootstrap_feature_store(Path('feature_repo')); df = generate_predictive_maintenance_dataset(600, 42); train_sklearn_pipeline(df, tracking_uri='sqlite:///mlruns.db')"
