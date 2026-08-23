"""
Local OpenAI-Compatible Mock Inference Engine
Provides a fast, zero-dependency, local inference server matching vLLM's OpenAI API format.
Allows running and testing the complete gateway, monitoring, load-testing, and demo UI
on developer laptops (Mac, Windows, Linux) without requiring an NVIDIA GPU or downloading multi-gigabyte models.
"""

import time
import json
import uuid
import asyncio
import argparse
from typing import List, AsyncGenerator
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

from src.serve.gateway.models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    UsageInfo,
    ModelListResponse,
    ModelCard
)

app = FastAPI(title="Local Mock LLM Inference Engine", version="1.0.0")

ACTIVE_MODEL_NAME = "my-llm"


def extract_or_generate_response(messages: List[ChatMessage]) -> str:
    """Simulates the fine-tuned model extracting structured JSON from the prompt."""
    last_user_msg = ""
    for m in reversed(messages):
        if m.role == "user":
            last_user_msg = m.content
            break

    # If the user context contains structured entities, extract them realistically
    if "Sarah Lin" in last_user_msg:
        data = {
            "name": "Dr. Sarah Lin",
            "email": "sarah.lin@biotech-innovations.org",
            "role": "Principal Scientist",
            "company": "BioTech Innovations"
        }
    elif "TXN" in last_user_msg or "Payment" in last_user_msg:
        data = {
            "transaction_id": "TXN-984210",
            "amount": 250.00,
            "currency": "USD",
            "status": "SETTLED",
            "merchant": "OpenAI Inc"
        }
    elif "ALERT" in last_user_msg or "CRITICAL" in last_user_msg:
        data = {
            "service": "payment-gateway",
            "severity": "CRITICAL",
            "error_code": "ERR_CONNECTION_TIMEOUT",
            "root_cause_hint": "database lock contention"
        }
    else:
        data = {
            "status": "processed",
            "extracted_entities": ["sample_entity_1", "sample_entity_2"],
            "model_version": "finetuned-qlora-v1",
            "confidence": 0.985
        }
    return json.dumps(data, indent=2)


async def stream_chat_generator(req: ChatCompletionRequest, completion_text: str) -> AsyncGenerator[str, None]:
    """Yields Server-Sent Events (SSE) chunks mimicking vLLM streaming."""
    req_id = f"chatcmpl-mock-{uuid.uuid4().hex[:8]}"
    created = int(time.time())

    # Send initial chunk with role
    first_chunk = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]
    }
    yield f"data: {json.dumps(first_chunk)}\n\n"

    # Simulate realistic TTFT and token generation speed (~40 tokens/s)
    tokens = completion_text.split(" ")
    for idx, token in enumerate(tokens):
        await asyncio.sleep(0.02)
        chunk = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "delta": {"content": token + " "}, "finish_reason": None}]
        }
        yield f"data: {json.dumps(chunk)}\n\n"

    # Final completion chunk
    final_chunk = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": req.model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    }
    yield f"data: {json.dumps(final_chunk)}\n\n"
    yield "data: [DONE]\n\n"


@app.get("/health")
def health():
    return {"status": "ok", "backend": "mock-inference-engine"}


@app.get("/v1/models", response_model=ModelListResponse)
def list_models():
    return ModelListResponse(data=[
        ModelCard(id=ACTIVE_MODEL_NAME, owned_by="organization"),
        ModelCard(id="base-model", owned_by="organization"),
        ModelCard(id="awq-quantized", owned_by="organization")
    ])


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    completion_text = extract_or_generate_response(req.messages)

    if req.stream:
        return StreamingResponse(
            stream_chat_generator(req, completion_text),
            media_type="text/event-stream"
        )

    # Non-streaming response
    prompt_tokens = sum(len(m.content.split()) for m in req.messages)
    comp_tokens = len(completion_text.split())

    resp = ChatCompletionResponse(
        id=f"chatcmpl-mock-{uuid.uuid4().hex[:8]}",
        model=req.model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content=completion_text),
                finish_reason="stop"
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
            total_tokens=prompt_tokens + comp_tokens
        )
    )
    return resp


def run_mock(port: int = 8000):
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run mock LLM engine")
    parser.add_argument("--port", type=int, default=8000, help="Listening port")
    args = parser.parse_args()
    run_mock(args.port)
