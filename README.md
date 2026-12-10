# Fine-Tune and Serve Your Own LLM

[![CI/CD Pipeline](https://github.com/iitking/Fine-tune-and-serve-your-own-LLM/actions/workflows/ci.yml/badge.svg)](https://github.com/iitking/Fine-tune-and-serve-your-own-LLM/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Stars](https://img.shields.io/github/stars/iitking/Fine-tune-and-serve-your-own-LLM?style=flat&color=yellow)](https://github.com/iitking/Fine-tune-and-serve-your-own-LLM/stargazers)

An end-to-end pipeline for fine-tuning an open-source LLM on custom data, aligning it with DPO, quantizing it, and serving it behind an OpenAI-compatible API — all runnable locally without a GPU.

---

## Overview

Starting from a base model (Qwen2.5-3B), this project:

1. **Generates & cleans training data** — synthetic instruction/response pairs with MinHash near-duplicate removal and PII scrubbing
2. **Fine-tunes with QLoRA** — 4-bit NF4 quantization + LoRA adapters, only training on assistant tokens
3. **Aligns with DPO** — trains on chosen vs. rejected response pairs to reduce chatty/hallucinated outputs
4. **Quantizes to AWQ / GGUF** — reduces model size from ~6.8 GB to ~2.1 GB while keeping accuracy
5. **Serves via FastAPI gateway** — OpenAI-compatible `/v1/chat/completions` with rate limiting, SHA-256 prompt cache, SSE streaming, and Prometheus metrics

The result on structured JSON extraction:

| | Base | After SFT | After DPO | After AWQ |
|---|---|---|---|---|
| JSON validity | 68.5% | 94.8% | 98.7% | 98.2% |
| Model size | 6.8 GB | 6.8 GB | 6.8 GB | **2.1 GB** |
| Throughput | 42 tok/s | 42 tok/s | 42 tok/s | **98 tok/s** |

---

## System Architecture

> Detailed technical breakdown: [`docs/architecture.md`](docs/architecture.md)

```mermaid
flowchart TD
    subgraph DATA["Data Pipeline"]
        A["Raw / Seed Samples"] --> B["Synthetic Gen\n(template engine)"]
        B --> C["Clean + Dedup\n(MinHash LSH, SHA-256, PII scrub)"]
        C --> D["ChatML Format\n+ Train / Val / Test Split"]
    end

    subgraph TRAIN["Training & Alignment"]
        D --> E["QLoRA SFT\n(4-bit NF4, LoRA r=16)"]
        E --> F["DPO Alignment\n(chosen vs rejected, β=0.1)"]
        F --> G["Merge LoRA Adapter\ninto Base Weights"]
    end

    subgraph COMPRESS["Quantization"]
        G --> H["AWQ 4-bit\n(2.1 GB, 98 tok/s)"]
        G --> I["GGUF Q4/Q8\n(llama.cpp / Ollama)"]
    end

    subgraph SERVE["Serving Stack"]
        H --> J["vLLM Engine :8000\n(PagedAttention, Continuous Batching)"]
        J --> K["FastAPI Gateway :8080\nAuth · Rate Limit · Cache · SSE"]
        K --> L["Client\n(OpenAI SDK / cURL)"]
        K --> M["Prometheus + Grafana\nTTFT · p95 latency · throughput"]
    end
```

---

## Quickstart (No GPU Needed)

The repo ships a mock inference engine so you can run and test everything locally.

```bash
git clone https://github.com/iitking/Fine-tune-and-serve-your-own-LLM.git
cd Fine-tune-and-serve-your-own-LLM
cp .env.example .env

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# Generate data, clean, split
make data-synthetic && make data-clean

# Run tests
make test

# Start mock inference engine (port 8000)
make mock

# Start API gateway (port 8080) — in a second terminal
make serve
```

Send a request:

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer sk-prod-supersecretkey123" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-llm",
    "messages": [{"role": "user", "content": "Extract: John Doe, 32, engineer, john@example.com"}],
    "temperature": 0.1
  }'
```

Or use the Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="sk-prod-supersecretkey123")
resp = client.chat.completions.create(
    model="my-llm",
    messages=[{"role": "user", "content": "Extract: John Doe, 32, engineer, john@example.com"}],
)
print(resp.choices[0].message.content)
```

---

## Project Layout

```
├── src/
│   ├── data/           # synthetic_gen, clean_dedup, format_chat, collect
│   ├── train/          # sft.py (QLoRA), dpo.py, merge_adapter.py
│   ├── eval/           # run_benchmarks, llm_judge, compare_models
│   ├── quantize/       # to_awq.py, to_gguf.sh
│   └── serve/
│       ├── gateway/    # FastAPI app: auth, guardrails, rate_limit, cache, main
│       ├── mock_engine.py
│       └── vllm_server.sh
├── configs/            # data.yaml, sft_qlora.yaml, dpo.yaml, serve.yaml
├── tests/              # 20 unit + integration tests
├── monitoring/         # prometheus.yml + Grafana dashboard JSON
├── loadtest/           # locustfile.py
├── notebooks/          # fine_tune_and_serve.ipynb
├── demo/               # Gradio chat UI (app.py)
└── docker-compose.yml  # full stack: vLLM + gateway + Redis + Prometheus + Grafana
```

---

## Key Implementation Details

### Data Pipeline (`src/data/`)

- [`synthetic_gen.py`](src/data/synthetic_gen.py) — generates domain-specific instruction/response pairs; also creates DPO pairs (clean JSON as "chosen", chatty response as "rejected")
- [`clean_dedup.py`](src/data/clean_dedup.py) — MinHash LSH with 64 permutations for near-duplicate detection; SHA-256 for exact dedup; regex PII scrubbing
- [`format_chat.py`](src/data/format_chat.py) — converts to ChatML format, splits train/val/test, cryptographically verifies no data leakage between splits

### Training (`src/train/`)

- [`sft.py`](src/train/sft.py) — QLoRA: `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, LoRA `r=16, alpha=32`; sets `labels=-100` on prompt tokens so loss is only computed on completions
- [`dpo.py`](src/train/dpo.py) — DPO with `beta=0.1`; loads chosen/rejected pairs from `data/processed/dpo_pairs.jsonl`
- [`merge_adapter.py`](src/train/merge_adapter.py) — merges LoRA weights back into base model for standalone vLLM/Ollama deployment

### Evaluation (`src/eval/`)

- [`run_benchmarks.py`](src/eval/run_benchmarks.py) — computes JSON validity, schema key accuracy, field F1, and generation throughput on the held-out test split
- [`llm_judge.py`](src/eval/llm_judge.py) — position-swap debiased LLM-as-a-Judge: runs each comparison twice with candidate order swapped to eliminate positional bias
- [`compare_models.py`](src/eval/compare_models.py) — aggregates metrics across base / SFT / DPO / AWQ variants into a comparison report

### API Gateway (`src/serve/gateway/`)

- [`main.py`](src/serve/gateway/main.py) — FastAPI app reverse-proxying to vLLM; supports both streaming (SSE) and non-streaming; exposes `/metrics` for Prometheus
- [`guardrails.py`](src/serve/gateway/guardrails.py) — input/output safety checks: prompt injection blocking, input length budget, and sensitive PII/secret redaction
- [`auth.py`](src/serve/gateway/auth.py) — Bearer token validation; tiered keys (standard/premium/admin); `/admin/keys` endpoint
- [`rate_limit.py`](src/serve/gateway/rate_limit.py) — sliding window token bucket with per-key limits; works in-memory or against Redis
- [`cache.py`](src/serve/gateway/cache.py) — SHA-256 of prompt → cached response; falls back gracefully if Redis is unavailable

### Docker Compose

```bash
docker compose up -d
```

Starts: vLLM `:8000` → gateway `:8080` → Redis `:6379` → Prometheus `:9090` → Grafana `:3000` → demo `:7860`

---

## Tests

```bash
pytest -v tests/
```

27 tests covering data pipeline (dedup, leakage), guardrails (prompt injection, PII redaction), rate limiter, cache, gateway auth, and end-to-end streaming through the mock engine.

For load testing:

```bash
# Spin up gateway first (make mock && make serve), then:
locust -f loadtest/locustfile.py --host=http://localhost:8080
```

---

## Running on a Real GPU

Replace the mock engine with a real vLLM server:

```bash
# Install GPU dependencies
pip install torch transformers peft trl datasets accelerate bitsandbytes autoawq

# Fine-tune
python -m src.train.sft --config configs/sft_qlora.yaml
python -m src.train.dpo --config configs/dpo.yaml
python -m src.train.merge_adapter

# Quantize
python -m src.quantize.to_awq

# Serve with vLLM
bash src/serve/vllm_server.sh
```

---

## 👨‍💻 Author

<div align="center">

<a href="https://github.com/iitking">
  <img src="https://github.com/iitking.png" width="100" height="100" style="border-radius:50%" alt="Nivesh Kumar Meena" />
</a>

### **Nivesh Kumar Meena**

**AI/ML Engineer** | B.Tech Electrical Engineering, **IIT Roorkee**

<a href="https://www.linkedin.com/in/nivesh-kumar-meena-a31465221/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
<a href="https://github.com/iitking"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" /></a>
<a href="mailto:niveshkr149@gmail.com"><img src="https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" /></a>

</div>

---

<div align="center">
  <sub>MIT License · © 2026 Nivesh Kumar Meena</sub>
</div>
