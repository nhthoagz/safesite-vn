SHELL := /bin/bash
export UV_PROJECT_ENVIRONMENT := $(HOME)/.venvs/safesite-vn

UV := uv
PY := $(UV) run python
CONFIG := configs/default.yaml
DATA_DIR := $(HOME)/data/safesite-vn

.DEFAULT_GOAL := help

.PHONY: help setup lint format test check data data-check train-smoke train eval \
        export bench demo app docker-build docker-run readme deploy clean

help:
	@echo "Targets: setup lint format test check data data-check train-smoke train eval export bench demo app docker-build docker-run readme deploy clean"

setup:
	$(UV) python install 3.11
	$(UV) sync --all-groups --no-install-package opencv-python

lint:
	$(UV) run ruff check .

format:
	$(UV) run ruff format .

test:
	$(UV) run pytest -q

check: lint test

data:
	$(PY) scripts/download_data.py --config $(CONFIG)

data-check:
	$(PY) scripts/check_data.py --config $(CONFIG)

train-smoke:
	$(PY) scripts/train.py --config $(CONFIG) --smoke

train:
	$(PY) scripts/train.py --config $(CONFIG)

eval:
	$(PY) scripts/eval.py --config $(CONFIG)

export:
	$(PY) scripts/export_onnx.py --config $(CONFIG)

bench:
	$(PY) scripts/benchmark.py --config $(CONFIG)

demo:
	$(PY) -m src.pipeline --config $(CONFIG) --demo

app:
	$(PY) app.py

docker-build:
	docker build -t safesite-vn:latest .

docker-run:
	docker run --rm -p 7860:7860 safesite-vn:latest

readme:
	$(PY) scripts/make_readme.py --config $(CONFIG)

deploy:
	$(PY) scripts/deploy_hf.py --config $(CONFIG)

clean:
	rm -rf .pytest_cache .ruff_cache logs/*.log logs/*.pid
