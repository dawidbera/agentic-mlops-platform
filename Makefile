VENV_BIN := $(shell if [ -d .venv/bin ]; then echo .venv/bin/; else echo ""; fi)
RUFF := $(VENV_BIN)ruff
MYPY := $(VENV_BIN)mypy
PYTEST := $(VENV_BIN)pytest
UVICORN := $(VENV_BIN)uvicorn

.PHONY: lint format typecheck test verify run

lint:
	$(RUFF) check src tests
	$(RUFF) format --check src tests

format:
	$(RUFF) check --fix src tests
	$(RUFF) format src tests

typecheck:
	$(MYPY) --strict src

test:
	$(PYTEST)

verify: lint typecheck test

run:
	$(UVICORN) platform_api.main:app --host 0.0.0.0 --port 8000 --reload
