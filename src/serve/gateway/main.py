"""
Production-Grade OpenAI-Compatible API Gateway
Built on FastAPI. Provides:
- API key authentication (Bearer token)
- Sliding-window rate limiting & burst handling
- SHA-256 prompt response caching (Redis / in-memory)
- Server-Sent Events (SSE) streaming reverse proxy
- Prometheus observability metrics (/metrics)
- Continuous learning feedback collector (/feedback)
- Upstream health probes (/health)
"""

import json
import logging
import os
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src.serve.gateway.auth import get_api_key, key_manager, require_admin_key
from src.serve.gateway.cache import compute_cache_key, response_cache
from src.serve.gateway.guardrails import guardrail_engine
from src.serve.gateway.models import (
    ApiKeyCreateRequest,
    ChatCompletionRequest,
    FeedbackRequest,
    HealthResponse,
    ModelCard,
    ModelListResponse,
)
from src.serve.gateway.rate_limit import enforce_rate_limit

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api-gateway")

# Upstream configuration
UPSTREAM_URL = os.getenv("VLLM_UPSTREAM_URL", "http://localhost:8000")
SERVED_MODEL = os.getenv("SERVED_MODEL_NAME", "my-llm")
FEEDBACK_FILE = "data/processed/feedback_loop.jsonl"

# Prometheus metrics
METRIC_REQUESTS_TOTAL = Counter(
    "llm_requests_total",
    "Total HTTP requests to LLM gateway",
    ["model", "endpoint", "status"]
)
METRIC_REQUEST_DURATION = Histogram(
    "llm_request_duration_seconds",
    "End-to-end request latency in seconds",
    ["model", "endpoint"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)
METRIC_TTFT = Histogram(
    "llm_time_to_first_token_seconds",
    "Time to first token for streaming responses in seconds",
    ["model"],
    buckets=[0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
)
METRIC_PROMPT_TOKENS = Counter("llm_prompt_tokens_total", "Total prompt tokens consumed", ["model"])
METRIC_COMPLETION_TOKENS = Counter("llm_completion_tokens_total", "Total completion tokens generated", ["model"])
METRIC_CACHE_HITS = Counter("llm_cache_hits_total", "Total cache hits")
METRIC_CACHE_MISSES = Counter("llm_cache_misses_total", "Total cache misses")
METRIC_GUARDRAIL_TRIGGERS = Counter(
    "llm_guardrail_triggers_total",
    "Total guardrail policy triggers",
    ["stage", "rule", "action"]
)

http_client: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global http_client
    logger.info(f"Initializing Gateway... Upstream Target: {UPSTREAM_URL}")
    http_client = httpx.AsyncClient(base_url=UPSTREAM_URL, timeout=60.0)
    os.makedirs(os.path.dirname(FEEDBACK_FILE), exist_ok=True)
    yield
    logger.info("Shutting down Gateway HTTP client...")
    if http_client:
        await http_client.aclose()


app = FastAPI(
    title="Fine-Tuned LLM Production Gateway",
    version="1.0.0",
    description="OpenAI-compatible inference gateway with auth, rate limits, caching, and observability.",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Liveness and readiness probe checking upstream inference connectivity."""
    upstream_status = "unavailable"
    try:
        if http_client:
            res = await http_client.get("/health", timeout=2.0)
            if res.status_code == 200:
                upstream_status = "healthy"
    except Exception:
        upstream_status = "unreachable"

    return HealthResponse(
        status="ok" if upstream_status == "healthy" else "degraded",
        gateway="healthy",
        upstream_engine=upstream_status,
        redis_connected=response_cache.redis is not None
    )


@app.get("/metrics")
def get_metrics():
    """Prometheus scrape endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/v1/models", response_model=ModelListResponse)
async def list_models(api_key: str = Depends(get_api_key)):
    """List available models."""
    return ModelListResponse(data=[
        ModelCard(id=SERVED_MODEL, owned_by="organization"),
        ModelCard(id="base-model", owned_by="organization"),
        ModelCard(id="awq-quantized", owned_by="organization")
    ])


@app.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    req_body: ChatCompletionRequest,
    api_key: str = Depends(get_api_key)
):
    """OpenAI-compatible Chat Completions endpoint."""
    start_time = time.perf_counter()
    model_name = req_body.model or SERVED_MODEL

    # 1. Enforce Rate Limiting (per-key tier limit)
    rpm_limit = key_manager.get_rate_limit(api_key)
    rate_headers = await enforce_rate_limit(api_key, rpm_override=rpm_limit)

    # 2. Input Guardrails (prompt injection, length, PII/secret redaction)
    input_guard = guardrail_engine.check_input(req_body.messages)
    if not input_guard.allowed:
        METRIC_GUARDRAIL_TRIGGERS.labels(
            stage="input",
            rule=input_guard.rule or "unknown",
            action=input_guard.action,
        ).inc()
        METRIC_REQUESTS_TOTAL.labels(model=model_name, endpoint="chat", status="400_guardrail").inc()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": input_guard.reason,
                "type": "guardrail_violation",
                "code": input_guard.rule,
            },
            headers=rate_headers,
        )

    if input_guard.action == "redacted":
        for rule in input_guard.triggered_rules:
            METRIC_GUARDRAIL_TRIGGERS.labels(stage="input", rule=rule, action="redacted").inc()

    guardrail_status = "REDACTED" if input_guard.action == "redacted" else "PASS"

    # 3. Check Cache (for non-streaming requests)
    if not req_body.stream:
        cache_key = compute_cache_key(model_name, req_body.messages, req_body.temperature or 0.7, req_body.max_tokens or 512)
        cached_resp = response_cache.get(cache_key)
        if cached_resp:
            METRIC_CACHE_HITS.inc()
            METRIC_REQUESTS_TOTAL.labels(model=model_name, endpoint="chat", status="200_cache_hit").inc()
            response = JSONResponse(content=cached_resp)
            for k, v in rate_headers.items():
                response.headers[k] = v
            response.headers["X-Cache"] = "HIT"
            response.headers["X-Guardrails"] = guardrail_status
            return response

    METRIC_CACHE_MISSES.inc()

    # 4. Handle Streaming (SSE)
    if req_body.stream:
        return await handle_streaming_chat(req_body, model_name, start_time, rate_headers, guardrail_status)

    # 5. Handle Non-Streaming Request via Upstream Engine
    try:
        assert http_client is not None
        upstream_resp = await http_client.post(
            "/v1/chat/completions",
            json=req_body.model_dump(exclude_none=True),
            timeout=60.0
        )
    except Exception as e:
        logger.error(f"Failed to communicate with upstream LLM engine: {e}")
        METRIC_REQUESTS_TOTAL.labels(model=model_name, endpoint="chat", status="502").inc()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Inference engine unreachable at {UPSTREAM_URL}: {e!s}"
        )

    duration = time.perf_counter() - start_time
    METRIC_REQUEST_DURATION.labels(model=model_name, endpoint="chat").observe(duration)
    METRIC_REQUESTS_TOTAL.labels(model=model_name, endpoint="chat", status=str(upstream_resp.status_code)).inc()

    if upstream_resp.status_code != 200:
        return JSONResponse(status_code=upstream_resp.status_code, content=upstream_resp.json())

    resp_data = upstream_resp.json()

    # 6. Output Guardrails (scrub any leaked secrets/PII in model output)
    output_guard = guardrail_engine.check_output(resp_data)
    if output_guard.action == "redacted":
        guardrail_status = "REDACTED"
        for rule in output_guard.triggered_rules:
            METRIC_GUARDRAIL_TRIGGERS.labels(stage="output", rule=rule, action="redacted").inc()

    # Track token metrics
    usage = resp_data.get("usage", {})
    METRIC_PROMPT_TOKENS.labels(model=model_name).inc(usage.get("prompt_tokens", 0))
    METRIC_COMPLETION_TOKENS.labels(model=model_name).inc(usage.get("completion_tokens", 0))

    # Save to Cache
    cache_key = compute_cache_key(model_name, req_body.messages, req_body.temperature or 0.7, req_body.max_tokens or 512)
    response_cache.set(cache_key, resp_data)

    response = JSONResponse(content=resp_data)
    for k, v in rate_headers.items():
        response.headers[k] = v
    response.headers["X-Cache"] = "MISS"
    response.headers["X-Guardrails"] = guardrail_status
    return response


async def handle_streaming_chat(
    req_body: ChatCompletionRequest,
    model_name: str,
    start_time: float,
    rate_headers: dict,
    guardrail_status: str = "PASS",
) -> StreamingResponse:
    """Streams Server-Sent Events from upstream while recording TTFT."""
    assert http_client is not None
    req = http_client.build_request(
        "POST",
        "/v1/chat/completions",
        json=req_body.model_dump(exclude_none=True)
    )

    async def stream_generator() -> AsyncGenerator[bytes, None]:
        first_token_recorded = False
        try:
            upstream_resp = await http_client.send(req, stream=True)
            async for chunk in upstream_resp.aiter_raw():
                if not first_token_recorded and b"delta" in chunk:
                    ttft = time.perf_counter() - start_time
                    METRIC_TTFT.labels(model=model_name).observe(ttft)
                    first_token_recorded = True
                yield chunk
            await upstream_resp.aclose()
            METRIC_REQUESTS_TOTAL.labels(model=model_name, endpoint="chat_stream", status="200").inc()
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            METRIC_REQUESTS_TOTAL.labels(model=model_name, endpoint="chat_stream", status="500").inc()

    headers = dict(rate_headers)
    headers["X-Accel-Buffering"] = "no"
    headers["X-Guardrails"] = guardrail_status
    return StreamingResponse(stream_generator(), media_type="text/event-stream", headers=headers)


@app.post("/feedback")
async def collect_feedback(feedback: FeedbackRequest, api_key: str = Depends(get_api_key)):
    """Logs user feedback (thumbs up / thumbs down) for the continuous learning feedback loop."""
    record = {
        "timestamp": time.time(),
        "api_key_tier": key_manager.get_tier(api_key),
        "request_id": feedback.request_id,
        "rating": feedback.rating,
        "prompt": feedback.prompt,
        "response": feedback.response,
        "tags": feedback.tags,
        "comment": feedback.comment
    }
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(f"Recorded feedback (rating={feedback.rating}) for req {feedback.request_id}")
    return {"status": "success", "message": "Feedback recorded for model continuous improvement."}


@app.post("/admin/keys")
async def create_api_key(req: ApiKeyCreateRequest, admin_key: str = Depends(require_admin_key)):
    """Admin endpoint to create a new API key."""
    new_key = f"sk-{req.tier[:4]}-{uuid.uuid4().hex[:12]}"
    key_manager.add_key(new_key, tier=req.tier, rate_limit=req.rate_limit_per_minute or 60)
    return {
        "status": "created",
        "api_key": new_key,
        "label": req.label,
        "tier": req.tier,
        "rate_limit_per_minute": req.rate_limit_per_minute or 60
    }


def run_server():
    host = os.getenv("GATEWAY_HOST", "0.0.0.0")
    port = int(os.getenv("GATEWAY_PORT", "8080"))
    uvicorn.run("src.serve.gateway.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    run_server()
