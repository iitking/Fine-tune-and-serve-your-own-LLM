# 🏛️ System Architecture: Fine-Tune & Serve LLM

This document provides a deep technical dive into the dual-plane architecture powering the **Fine-Tune & Serve Your Own LLM** repository.

```mermaid
flowchart TD
    subgraph TP["Training & Alignment Plane"]
        D1["Raw Data / Scrapes"] --> D2["Synthetic Data Gen (Teacher LLM)"]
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

## 1. Training & Alignment Plane

### 1.1 Supervised Fine-Tuning (SFT) with QLoRA
- **Quantization:** Base weights loaded in 4-bit NormalFloat (`nf4`) with double quantization to compress FP16 weights by $4\times$.
- **LoRA Hyperparameters:**
  - Rank $r = 16$, $\alpha = 32$ (scaling factor $\alpha/r = 2.0$), dropout $0.05$.
  - Target modules: Attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) + MLP projections (`gate_proj`, `up_proj`, `down_proj`).
- **Prompt Token Loss Masking:**
  - Tokenizer applies standard ChatML format (`<|im_start|>system...<|im_start|>user...<|im_start|>assistant...`).
  - Loss labels for system and user tokens are masked with `-100`. Gradients are computed **exclusively on assistant response tokens**, preventing the model from memorizing prompt distributions.

### 1.2 Direct Preference Optimization (DPO)
- Eliminates the need for training a separate reward model or complex PPO actor-critic setups.
- Optimizes the implicit reward objective:
  $$\mathcal{L}_{\text{DPO}}(\theta; \pi_{\text{ref}}) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w | x)}{\pi_{\text{ref}}(y_w | x)} - \beta \log \frac{\pi_\theta(y_l | x)}{\pi_{\text{ref}}(y_l | x)} \right) \right]$$
- $\beta = 0.1$ controls divergence penalty relative to the reference model.
- Trains out undesirable behaviors: conversational chatter (`"Sure, here is your JSON..."`), syntax markdown backticks, and missing schema properties.

---

## 2. Serving Plane & Inference Optimization

### 2.1 vLLM High-Throughput Engine
- **PagedAttention:** Partitions the Key-Value (KV) cache into non-contiguous virtual memory blocks, eliminating external memory fragmentation and increasing batch concurrency by $2\times$ to $4\times$.
- **Continuous Batching:** Dynamically interleaves incoming requests at iteration-level granularity, avoiding idle bubbles common in naive static batching.
- **Prefix Caching:** Identifies shared prompt prefixes (such as system instructions and schema definitions). KV caches for identical prefix tokens are reused across distinct requests with zero recalculation latency.

### 2.2 API Gateway Architecture (FastAPI)
The API Gateway sits in front of the inference engine as a reverse proxy exposing OpenAI-compliant endpoints:
1. **Authentication:** Bearer token verification supporting user roles and tier allocations.
2. **Rate Limiting:** Sliding-window token bucket algorithm tracking request rates and burst tolerances. Supports both local memory and distributed Redis stores.
3. **Response Caching:** SHA-256 hash of `(model, messages, temperature, max_tokens)` serves repeated requests with sub-millisecond response times.
4. **SSE Streaming:** Server-Sent Events forwarded chunk-by-chunk while monitoring Time-To-First-Token (TTFT).

---

## 3. Telemetry & Continuous Feedback Loop

- **Prometheus Metrics:**
  - `llm_requests_total`: Request volume sliced by model, endpoint, and status.
  - `llm_request_duration_seconds`: Histogram tracking end-to-end latency percentiles (p50, p95, p99).
  - `llm_time_to_first_token_seconds`: Tracks responsiveness for streaming consumers.
  - `llm_completion_tokens_total`: Measures generation throughput (tokens/sec).
- **Feedback Loop:**
  - Every interaction can receive a `+1` (Helpful) or `-1` (Inaccurate) rating from users via `/feedback`.
  - Negative ratings are logged with their prompt context and routed into the synthetic generation pipeline for corrective fine-tuning in subsequent rounds.
