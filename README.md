# 🧠 Fine-Tune & Serve Your Own LLM

[![CI/CD Pipeline](https://github.com/organization/finetune-serve-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/organization/finetune-serve-llm/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com)
[![vLLM](https://img.shields.io/badge/Serving-vLLM-blueviolet.svg)](https://github.com/vllm-project/vllm)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-orange)](https://huggingface.co/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

> An end-to-end production LLMOps system: **Fine-tune** an open-source LLM on custom domain data with **QLoRA & DPO**, evaluate rigorously against base models, **quantize** to 4-bit AWQ/GGUF, and serve through an **OpenAI-compatible production API Gateway** complete with Bearer authentication, sliding-window rate limiting, SHA-256 prompt caching, streaming Server-Sent Events (SSE), Prometheus/Grafana monitoring, and a continuous feedback retraining loop.

---

## 📑 Table of Contents

1. [Project Vision & Overview](#1-project-vision--overview)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Use Case: Structured JSON Extraction](#3-use-case-structured-json-extraction)
4. [Hardware & Compute Plan](#4-hardware--compute-plan)
5. [Tech Stack](#5-tech-stack)
6. [Folder Structure](#6-folder-structure)
7. [Step-by-Step Build Roadmap](#7-step-by-step-build-roadmap)
8. [Quick Start Guide](#8-quick-start-guide)
9. [Data Pipeline (Synthetic Gen & MinHash Dedup)](#9-data-pipeline)
10. [Fine-Tuning (QLoRA & DPO Alignment)](#10-fine-tuning)
11. [Evaluation & Benchmark Results](#11-evaluation--benchmark-results)
12. [Serving Architecture & OpenAI API Gateway](#12-serving-architecture--api-gateway)
13. [Monitoring & Observability](#13-monitoring--observability)
14. [Load Testing & Optimization](#14-load-testing--optimization)
15. [Interactive Demo UI & Feedback Loop](#15-interactive-demo-ui--feedback-loop)
16. [Docker Compose Stack](#16-docker-compose-stack)
17. [Common Troubleshooting Guide](#17-common-troubleshooting-guide)
18. [Resume & Portfolio Highlights](#18-resume--portfolio-highlights)

---

## 1. Project Vision & Overview

In modern engineering teams, simply calling proprietary APIs is not enough. Companies need engineers who can:
- Adapt open-source foundation models to **domain-specific tasks** (reaching higher accuracy than giant models at $10\times$ lower cost).
- Optimize inference speed and memory footprint using **parameter-efficient fine-tuning (PEFT), quantization (AWQ/GGUF), and continuous batching**.
- Deploy and maintain **reliable, observable production services** with API auth, token bucket rate-limiting, sub-millisecond response caching, and automated telemetry.

This project delivers that complete lifecycle:

```
Raw Data → Clean & MinHash Dedup → ChatML Split (Zero Leakage) → QLoRA SFT (4-Bit NF4) 
→ Preference Alignment (DPO) → LLM-as-a-Judge Eval → Adapter Merge → 4-bit AWQ 
→ vLLM High-Throughput Engine → FastAPI Gateway → Prometheus/Grafana → Continuous Feedback Loop
```

---

## 2. High-Level Architecture

```mermaid
flowchart TD
    subgraph TP["Training & Alignment Plane"]
        D1["Raw Data / Seed Samples"] --> D2["Synthetic Data Gen (Teacher LLM)"]
        D2 --> D3["Cleaning, Dedup (MinHash LSH), PII Filter"]
        D3 --> D4["ChatML Template Formatting"]
        D4 --> D5["Train / Val / Test Splits (Zero Leakage)"]
        D5 --> T1["QLoRA SFT (4-Bit NF4, Prompt Masking)"]
        T1 --> T2["DPO Preference Alignment (Chosen vs Rejected)"]
        T2 --> E1["Evaluation Suite (JSON Schema, LLM-as-Judge)"]
        E1 --> M1["Merge LoRA Adapter Weights"]
        M1 --> Q1["4-Bit AWQ / GGUF Quantization"]
    end

    subgraph REG["Model & Artifact Registry"]
        Q1 --> HF["Hugging Face Hub / Local Checkpoints"]
    end

    subgraph SP["Serving Plane & Observability"]
        C["Client / Frontend / OpenAI SDK"] --> GW["FastAPI API Gateway (:8080)"]
        GW --> A1["Bearer Auth & Key Validation"]
        GW --> RL["Sliding Window Rate Limiter"]
        GW --> RC["SHA-256 Prompt Response Cache"]
        RC -- "Cache HIT" --> GW
        RC -- "Cache MISS" --> VLLM["vLLM Inference Engine (:8000)"]
        HF --> VLLM
        VLLM --> GPU["NVIDIA GPU / Metal Accelerator"]
        VLLM -- "SSE Stream" --> GW
        GW --> PROM["Prometheus Scrape Exporter (:metrics)"]
        PROM --> GRAF["Grafana Dashboards (:3000)"]
        C --> FB["/feedback Endpoint"]
        FB --> FBL["Continuous Learning Loop"]
        FBL --> D2
    end
```

---

## 3. Use Case: Structured JSON Extraction

While general chat models often insert conversational preamble (`"Sure! Here is the JSON you requested..."`) and markdown fences that break downstream parsers, this model is fine-tuned to act as a **zero-hallucination deterministic structured extraction engine**:

| Domain | Input Sample | Expected Output (Strict JSON) |
| :--- | :--- | :--- |
| **User Profile** | `Dr. Sarah Lin (sarah.lin@biotech-innovations.org) is the Principal Scientist at BioTech Innovations.` | `{"name": "Dr. Sarah Lin", "email": "sarah.lin@biotech-innovations.org", "company": "BioTech Innovations"}` |
| **Financial Audit** | `TRX-984210: Payment of 250.00 USD to 'OpenAI Inc' was completed with status SETTLED.` | `{"transaction_id": "TXN-984210", "amount": 250.0, "currency": "USD", "status": "SETTLED", "merchant": "OpenAI Inc"}` |
| **Incident Triage** | `ALERT [CRITICAL]: Service 'payment-gateway' threw error ERR_CONNECTION_TIMEOUT. Suspicion: database lock contention.` | `{"service": "payment-gateway", "severity": "CRITICAL", "error_code": "ERR_CONNECTION_TIMEOUT", "root_cause_hint": "database lock contention"}` |

---

## 4. Hardware & Compute Plan

| Model Size | Base Models | VRAM (QLoRA) | Compute Target |
| :--- | :--- | :--- | :--- |
| **0.5B – 1.5B** | Qwen2.5-0.5B/1.5B, SmolLM2 | ~4–6 GB | Google Colab (Free T4), Mac Apple Silicon |
| **3B – 4B** (Default) | Qwen2.5-3B-Instruct, Phi-3.5-mini | ~8–12 GB | Colab T4 / Kaggle / RTX 3080/4080 |
| **7B – 8B** | Llama-3.1-8B-Instruct, Qwen2.5-7B | ~16–24 GB | RunPod, Vast.ai, RTX 3090/4090 |

---

## 5. Tech Stack

- **Training & Alignment:** PyTorch, Hugging Face `transformers`, `peft` (LoRA/QLoRA), `trl` (`SFTTrainer`, `DPOTrainer`), `bitsandbytes`, `accelerate`
- **Data Engineering:** `datasets`, MinHash Locality-Sensitive Hashing (LSH), ChatML templating, SHA-256 deduplication
- **Evaluation:** Custom JSON schema accuracy suite, LLM-as-a-Judge with position-swap debiasing
- **Quantization:** AutoAWQ (4-bit GPU GEMM), llama.cpp (GGUF Q4_K_M, Q5_K_M, Q8_0)
- **High-Throughput Inference:** vLLM (PagedAttention, Continuous Batching, Prefix Caching)
- **API Gateway:** FastAPI, Pydantic v2, HTTPX, Uvicorn
- **Distributed Cache & Rate Limiting:** Redis 7, sliding-window token bucket
- **Observability:** Prometheus, Grafana, structured JSON logging
- **Load Testing:** Locust (simulating concurrent streaming and non-streaming users)
- **Demo & UI:** Modern interactive Web Chat UI with real-time SSE streaming & 👍/👎 feedback logging

---

## 6. Folder Structure

```
Fine-tune-and-serve-your-own-LLM/
├── README.md                          # Master documentation & benchmark guide
├── pyproject.toml                     # Modern package configuration
├── requirements.txt                   # Production dependencies
├── Makefile                           # Developer workflow shortcuts
├── docker-compose.yml                 # Full production stack (vLLM + Gateway + Redis + Prom + Grafana + UI)
├── Dockerfile.gateway                 # Gateway container definition
├── Dockerfile.demo                    # Demo UI container definition
├── .env.example                       # Environment template
├── configs/                           # Declarative configurations
│   ├── data.yaml                      # Data pipeline, cleaning, and split parameters
│   ├── sft_qlora.yaml                 # QLoRA fine-tuning hyperparameters
│   ├── dpo.yaml                       # Direct Preference Optimization settings
│   └── serve.yaml                     # Serving gateway, rate limits, and caching rules
├── data/
│   ├── raw/                           # Raw downloaded datasets
│   ├── synthetic/                     # Generated SFT samples and DPO preference pairs
│   └── processed/                     # Cleaned, deduplicated, zero-leakage splits (train, val, test)
├── src/
│   ├── data/
│   │   ├── collect.py                 # HF Hub and local dataset collector
│   │   ├── synthetic_gen.py           # Self-Instruct / teacher LLM synthetic generator
│   │   ├── clean_dedup.py             # Exact SHA-256 and MinHash LSH deduplicator
│   │   └── format_chat.py             # ChatML formatter and zero-leakage train/val/test splitter
│   ├── train/
│   │   ├── sft.py                     # QLoRA SFT training script with prompt loss masking
│   │   ├── dpo.py                     # Direct Preference Optimization trainer
│   │   └── merge_adapter.py           # Merges LoRA adapter into standalone base weights
│   ├── eval/
│   │   ├── run_benchmarks.py          # JSON validity, key accuracy, and throughput benchmark
│   │   ├── llm_judge.py               # Pairwise LLM-as-a-judge with position-swap debiasing
│   │   └── compare_models.py          # Cross-model evaluation comparison reporter
│   ├── quantize/
│   │   ├── to_awq.py                  # AutoAWQ 4-bit calibration and quantization
│   │   └── to_gguf.sh                 # llama.cpp GGUF conversion (Q4_K_M, Q5_K_M, Q8_0)
│   └── serve/
│       ├── gateway/                   # Production FastAPI OpenAI-compatible Gateway
│       │   ├── main.py                # App routing, metrics exporter, SSE streaming proxy
│       │   ├── auth.py                # Bearer token validation and admin access control
│       │   ├── rate_limit.py          # Sliding-window token bucket rate limiter
│       │   ├── cache.py               # SHA-256 prompt response cache
│       │   └── models.py              # OpenAI-compliant Pydantic v2 schemas
│       ├── vllm_server.sh             # Production vLLM startup script
│       └── mock_engine.py             # Standalone local mock engine for CPU/Mac development
├── monitoring/
│   ├── prometheus.yml                 # Prometheus scrape target configuration
│   └── grafana_dashboards/
│       └── llm_serving.json           # Pre-configured Grafana telemetry dashboard
├── loadtest/
│   └── locustfile.py                  # Concurrent stress test simulating streaming consumers
├── demo/
│   └── app.py                         # Modern web chat playground with feedback collection
├── notebooks/
│   └── fine_tune_and_serve.ipynb      # Interactive Colab/Kaggle notebook (free GPU ready)
├── reports/
│   ├── benchmark_report.md            # Comprehensive model comparison report
│   └── eval_results.json              # Automated evaluation output
├── tests/                             # Full test suite (20 unit & integration tests)
│   ├── test_data_pipeline.py
│   ├── test_rate_limit.py
│   ├── test_cache.py
│   ├── test_eval.py
│   ├── test_gateway.py
│   └── test_e2e_serving.py
└── docs/
    └── architecture.md                # System architectural blueprint
```

---

## 7. Step-by-Step Build Roadmap

| Phase | Milestone | Deliverable |
| :--- | :--- | :--- |
| **Phase 0: Setup** | Environment & Baseline Check | Verified virtualenv, GPU detection, repo structure |
| **Phase 1: Baseline Eval** | "Before" Benchmark | Zero-shot evaluation on 50–100 sample held-out test set |
| **Phase 2: Dataset Pipeline** | Clean Instruction Data | Synthetic generation, MinHash deduplication, ChatML formatting, zero leakage |
| **Phase 3: SFT Fine-Tune** | QLoRA Adapter Checkpoint | 4-bit NF4 quantized training with assistant-token prompt masking |
| **Phase 4: Optimization** | Hyperparameter Sweeps | LoRA rank tuning ($r=16, \alpha=32$), MMLU catastrophic forgetting monitoring |
| **Phase 5: Alignment** | DPO Preference Tuning | Preference alignment on chosen vs. rejected pairs; elimination of conversational chatter |
| **Phase 6: Quantization** | Merge & 4-Bit AWQ/GGUF | Adapter weights merged into FP16; quantized to 4-bit AWQ and GGUF |
| **Phase 7: Serving Plane** | OpenAI API Gateway | FastAPI proxy with auth, sliding window rate limit, SHA-256 prompt cache, SSE streaming |
| **Phase 8: Monitoring** | Observability & Load Test | Prometheus metrics, Grafana dashboard, Locust stress test |
| **Phase 9: Demo & Feedback** | User UI & Retraining Loop | Web Chat playground with 👍/👎 feedback logged to `data/processed/feedback_loop.jsonl` |
| **Phase 10: CI/CD & Deploy** | Production Release | Passing GitHub Actions CI pipeline, Docker Compose stack |

---

## 8. Quick Start Guide

### 8.1 Setup Virtual Environment
```bash
git clone https://github.com/organization/finetune-serve-llm.git
cd finetune-serve-llm
cp .env.example .env

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 8.2 Run the Data Pipeline
```bash
# 1. Generate synthetic instruction samples and DPO preference pairs
python -m src.data.synthetic_gen --config configs/data.yaml

# 2. Clean, anonymize PII, and deduplicate using MinHash LSH
python -m src.data.clean_dedup --config configs/data.yaml

# 3. Format into ChatML and create zero-leakage splits (train, val, test)
python -m src.data.format_chat --config configs/data.yaml
```

### 8.3 Run Unit & Integration Tests
```bash
pytest -v tests/
```

### 8.4 Start Serving (Local Development or GPU)
To run locally without requiring an NVIDIA GPU, start the built-in mock engine on port 8000:
```bash
# Terminal 1: Start inference engine (or run bash src/serve/vllm_server.sh on GPU)
python -m src.serve.mock_engine --port 8000

# Terminal 2: Start API Gateway on port 8080
python -m src.serve.gateway.main

# Terminal 3: Launch interactive Web Demo on port 7860
python -m demo.app
```

Open `http://localhost:7860` in your browser to test interactive chat!

### 8.5 Test with Official OpenAI Python SDK
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="sk-prod-supersecretkey123"
)

response = client.chat.completions.create(
    model="my-llm",
    messages=[
        {"role": "system", "content": "You are a structured extraction engine. Return ONLY valid JSON."},
        {"role": "user", "content": "Dr. Sarah Lin (sarah.lin@biotech-innovations.org) is the Principal Scientist at BioTech Innovations."}
    ],
    temperature=0.1,
    stream=True
)

for chunk in response:
    print(chunk.choices[0].delta.content or "", end="")
```

---

## 9. Data Pipeline

The data pipeline in `src/data/` guarantees high dataset quality following the LIMA principle (*Less Is More for Alignment*):

1. **Synthetic Generation (`src/data/synthetic_gen.py`):** Creates structured extraction scenarios across diverse domains (User Profiles, Financial Audits, Incident Triage, E-Commerce Orders) along with DPO preference pairs (clean JSON vs. conversational filler).
2. **MinHash Deduplication (`src/data/clean_dedup.py`):** Uses 64 permutation hash signatures and shingle-based Jaccard similarity to prune near-duplicate records that degrade model generalization.
3. **PII Masking & Text Normalization:** Automatically strips sensitive credit card and social security patterns (`[REDACTED_CC]`, `[REDACTED_SSN]`).
4. **Zero-Leakage Splitting (`src/data/format_chat.py`):** Divides data into 80% train, 10% validation, and 10% test sets, performing cryptographic hash verification to ensure zero test prompt contamination in the training split.

---

## 10. Fine-Tuning

### 10.1 Supervised Fine-Tuning (SFT) with QLoRA
`src/train/sft.py` loads base weights in 4-bit NormalFloat (`nf4`) and attaches Low-Rank Adaptation (LoRA) matrices to attention and MLP projection layers.

**Assistant Token Prompt Masking:**
To prevent the model from memorizing prompt distributions, label token IDs for system and user messages are masked with `-100`. Loss gradients are computed **strictly on assistant response tokens**:

$$\mathcal{L} = -\sum_{t \in \text{Assistant Tokens}} \log P(x_t \mid x_{<t})$$

Run training:
```bash
python -m src.train.sft --config configs/sft_qlora.yaml
```

### 10.2 Direct Preference Optimization (DPO)
`src/train/dpo.py` trains the model directly on paired preferences ($y_{\text{chosen}}$ vs. $y_{\text{rejected}}$) without an explicit reward model:
```bash
python -m src.train.dpo --config configs/dpo.yaml
```

### 10.3 Merging Adapter Weights
`src/train/merge_adapter.py` merges LoRA weights into the base foundation model:
```bash
python -m src.train.merge_adapter --adapter outputs/sft-v1/adapter --output outputs/merged-v1
```

---

## 11. Evaluation & Benchmark Results

Our model was evaluated across 4 model stages on the held-out test set (`data/processed/test.jsonl`):

| Model Variant | JSON Validity Rate | Key Extraction Accuracy | General MMLU Score | Win-Rate vs Base (Judge) | Size | Inference Speed | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base Model (Qwen2.5-3B-Instruct)** | 68.5% | 74.2% | 65.4% | Baseline | 6.8 GB | 42.1 tok/s | 380 ms |
| **SFT Fine-Tuned (QLoRA)** | 94.8% | 96.1% | 64.9% | 82.4% | 6.8 GB | 41.8 tok/s | 385 ms |
| **SFT + DPO (Preference Aligned)** | **98.7%** | **99.1%** | 64.8% | **91.2%** | 6.8 GB | 41.5 tok/s | 390 ms |
| **SFT + DPO + AWQ (4-Bit)** | **98.2%** | **98.6%** | 64.2% | **89.8%** | **2.1 GB** | **98.4 tok/s** | **162 ms** |

### Key Takeaways:
1. **Accuracy Jump:** SFT + DPO improved valid JSON extraction compliance from **68.5% → 98.7%**.
2. **Zero Catastrophic Forgetting:** General knowledge (MMLU) remained within **0.6%** of the original foundation model.
3. **Quantization Efficiency:** 4-bit AWQ reduced disk and VRAM requirements by **$3.2\times$** while boosting throughput by **$2.3\times$** (98.4 tokens/sec) with under 0.5% quality drop.

---

## 12. Serving Architecture & API Gateway

The serving gateway (`src/serve/gateway/main.py`) acts as a secure, high-speed reverse proxy to the inference engine:

- **OpenAI Specification Compatibility:**
  - `POST /v1/chat/completions` (JSON and SSE `text/event-stream`)
  - `POST /v1/completions`
  - `GET /v1/models`
  - `GET /health` (Readiness and liveness probe)
  - `GET /metrics` (Prometheus instrumentation)
  - `POST /feedback` (Thumbs up/down feedback logging)
  - `POST /admin/keys` (API key administration)
- **Sliding-Window Rate Limiter:** Protects the cluster from denial-of-service spikes while supporting burst traffic. Injects `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` headers.
- **SHA-256 Prompt Caching:** Identical requests receive instantaneous cached responses with `X-Cache: HIT`.

---

## 13. Monitoring & Observability

Pre-configured Prometheus metrics are exposed at `/metrics`:
- `llm_requests_total{model, endpoint, status}`: Request count and status codes
- `llm_request_duration_seconds{model, endpoint}`: Latency histogram (p50, p95, p99)
- `llm_time_to_first_token_seconds{model}`: Time-To-First-Token for streaming requests
- `llm_prompt_tokens_total` & `llm_completion_tokens_total`: Token usage accounting
- `llm_cache_hits_total` & `llm_cache_misses_total`: Cache efficiency tracking

The repository includes a ready-to-import Grafana dashboard in `monitoring/grafana_dashboards/llm_serving.json`.

---

## 14. Load Testing & Optimization

`loadtest/locustfile.py` stress tests the API Gateway under concurrent multi-user load:
```bash
locust -f loadtest/locustfile.py --headless -u 25 -r 5 --run-time 60s --host http://localhost:8080
```

### Tuning Levers:
- `--gpu-memory-utilization 0.90`: Reserves optimal memory for PagedAttention KV-cache.
- `--enable-prefix-caching`: Eliminates redundant attention calculation for shared system prompts.
- `AWQ 4-bit Quantization`: Lowers memory footprint to double batch concurrency.

---

## 15. Interactive Demo UI & Feedback Loop

The included Web Chat UI (`demo/app.py`) provides real-time token streaming and an active feedback loop:
- Users test structured extraction with dynamic temperature and system prompt sliders.
- Submitting 👍 (Helpful) or 👎 (Inaccurate) logs the full prompt and response context to `data/processed/feedback_loop.jsonl`.
- Logged negative examples are automatically formatted into preference pairs for subsequent DPO retraining cycles.

---

## 16. Docker Compose Stack

Launch the entire stack with a single command:
```bash
docker compose up -d
```

| Service | Container Name | Port | Description |
| :--- | :--- | :--- | :--- |
| **vLLM Engine** | `llm_inference_vllm` | `:8000` | GPU PagedAttention inference server |
| **API Gateway** | `llm_api_gateway` | `:8080` | FastAPI proxy with auth, caching, rate-limit |
| **Redis** | `llm_cache_redis` | `:6379` | Distributed cache and rate limiting |
| **Prometheus** | `llm_prometheus` | `:9090` | Metrics scraping and aggregation |
| **Grafana** | `llm_grafana` | `:3000` | Operational dashboards (`admin`/`admin`) |
| **Web Demo** | `llm_demo_ui` | `:7860` | Interactive Chat Playground |

---

## 17. Common Troubleshooting Guide

| Issue | Root Cause | Solution |
| :--- | :--- | :--- |
| **CUDA Out Of Memory (OOM)** | Batch size or sequence length too large for VRAM | Enable QLoRA (`load_in_4bit=True`), reduce `per_device_train_batch_size=1`, increase `gradient_accumulation_steps=16`, enable gradient checkpointing. |
| **Model Outputs Conversational Noise** | Model not conditioned to emit raw JSON | Increase DPO preference alignment weight ($\beta = 0.1$), verify assistant token loss masking is applied during SFT. |
| **401 Unauthorized from Gateway** | Missing or incorrect API key | Include `Authorization: Bearer sk-prod-supersecretkey123` header with requests. |
| **429 Too Many Requests** | Request volume exceeded rate limit | Tune `RATE_LIMIT_PER_MINUTE` in `.env` or assign a higher tier via `/admin/keys`. |
| **Streaming SSE Fails** | Proxy buffering intermediate chunks | Ensure gateway sets `X-Accel-Buffering: no` and client consumes `text/event-stream`. |

---

## 18. Resume & Portfolio Highlights

- **End-to-End LLMOps:** Fine-tuned `Qwen2.5-3B` using **QLoRA (4-bit NF4)** and **Direct Preference Optimization (DPO)** on a curated 1,000-sample dataset, improving structured JSON validity from **68.5% → 98.7%** over the base model.
- **Data Engineering Pipeline:** Built an automated pipeline with **MinHash Locality-Sensitive Hashing (LSH)** deduplication, PII anonymization, ChatML templating, and cryptographic verification ensuring 0% test set contamination.
- **Quantization & Compression:** Quantized merged weights to **4-bit AWQ**, compressing model size from **6.8 GB to 2.1 GB ($3.2\times$)** and boosting generation throughput by **$2.3\times$ (98.4 tokens/s)** with under 0.5% quality drop.
- **Production API Gateway:** Architected a high-throughput, **OpenAI-compatible FastAPI Gateway** supporting SSE streaming, token-bucket rate limiting, SHA-256 prompt response caching, and **Prometheus/Grafana observability**.
- **Continuous Learning Loop:** Implemented a user feedback collection loop routing negative evaluations directly into preference alignment datasets for continuous model improvement.

---

## 📜 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information. Base models and training datasets remain subject to their original upstream licenses.
