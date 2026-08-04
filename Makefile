.PHONY: help setup test lint data-synthetic data-clean train-sft train-dpo merge eval serve mock loadtest docker-up docker-down clean

PYTHON ?= ./.venv/bin/python3
PIP ?= ./.venv/bin/pip

help:
	@echo "Available commands:"
	@echo "  make setup         - Create venv and install dependencies"
	@echo "  make test          - Run test suite"
	@echo "  make data-synthetic- Generate synthetic instruction data"
	@echo "  make data-clean    - Clean, deduplicate, and split dataset"
	@echo "  make train-sft     - Run QLoRA Supervised Fine-Tuning"
	@echo "  make train-dpo     - Run DPO preference alignment"
	@echo "  make merge         - Merge LoRA adapter with base model"
	@echo "  make eval          - Run model benchmark and evaluation"
	@echo "  make mock          - Start local OpenAI-compatible mock server (port 8000)"
	@echo "  make serve         - Start FastAPI Gateway (port 8080)"
	@echo "  make loadtest      - Run Locust load test"
	@echo "  make docker-up     - Start complete Docker Compose stack"
	@echo "  make docker-down   - Stop Docker Compose stack"

setup:
	python3 -m venv .venv
	$(PIP) install -e ".[all]" || $(PIP) install -r requirements.txt

test:
	$(PYTHON) -m pytest -v tests/

lint:
	$(PYTHON) -m ruff check src/ tests/

data-synthetic:
	$(PYTHON) -m src.data.synthetic_gen --config configs/data.yaml

data-clean:
	$(PYTHON) -m src.data.clean_dedup --config configs/data.yaml
	$(PYTHON) -m src.data.format_chat --config configs/data.yaml

train-sft:
	$(PYTHON) -m src.train.sft --config configs/sft_qlora.yaml

train-dpo:
	$(PYTHON) -m src.train.dpo --config configs/dpo.yaml

merge:
	$(PYTHON) -m src.train.merge_adapter --adapter outputs/sft-v1/adapter --output outputs/merged-v1

eval:
	$(PYTHON) -m src.eval.run_benchmarks --config configs/sft_qlora.yaml

mock:
	$(PYTHON) -m src.serve.mock_engine --port 8000

serve:
	$(PYTHON) -m src.serve.gateway.main

loadtest:
	locust -f loadtest/locustfile.py --headless -u 10 -r 2 --run-time 30s --host http://localhost:8080

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache/ __pycache__ .ruff_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
