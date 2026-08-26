"""
End-to-End Live Integration Test: Gateway + Inference Engine
"""

import pytest
import json
from httpx import AsyncClient, ASGITransport
from src.serve.gateway.main import app
import src.serve.gateway.main as gw_main
from src.serve.mock_engine import app as mock_engine_app

API_KEY = "sk-prod-supersecretkey123"


@pytest.mark.asyncio
async def test_e2e_chat_completion_with_caching():
    # Setup mock engine transport inside gw_main.http_client
    mock_transport = ASGITransport(app=mock_engine_app)
    mock_client = AsyncClient(transport=mock_transport, base_url="http://localhost:8000")
    gw_main.http_client = mock_client

    gw_transport = ASGITransport(app=app)
    async with AsyncClient(transport=gw_transport, base_url="http://localhost:8080") as client:
        payload = {
            "model": "my-llm",
            "messages": [
                {"role": "system", "content": "Extract structured JSON."},
                {"role": "user", "content": "Dr. Sarah Lin (sarah.lin@biotech-innovations.org) is the Principal Scientist."}
            ],
            "temperature": 0.1,
            "max_tokens": 256,
            "stream": False
        }

        # 1. First Call: Cache MISS
        resp1 = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=payload
        )
        assert resp1.status_code == 200
        assert resp1.headers.get("X-Cache") == "MISS"
        body1 = resp1.json()
        assert "choices" in body1
        content1 = body1["choices"][0]["message"]["content"]
        assert "Sarah Lin" in content1

        # 2. Second Call: Cache HIT (Sub-millisecond retrieval)
        resp2 = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=payload
        )
        assert resp2.status_code == 200
        assert resp2.headers.get("X-Cache") == "HIT"
        body2 = resp2.json()
        assert body2["choices"][0]["message"]["content"] == content1


@pytest.mark.asyncio
async def test_e2e_streaming_chat_completion():
    # Setup mock engine transport inside gw_main.http_client
    mock_transport = ASGITransport(app=mock_engine_app)
    mock_client = AsyncClient(transport=mock_transport, base_url="http://localhost:8000")
    gw_main.http_client = mock_client

    gw_transport = ASGITransport(app=app)
    async with AsyncClient(transport=gw_transport, base_url="http://localhost:8080") as client:
        payload = {
            "model": "my-llm",
            "messages": [
                {"role": "system", "content": "Extract structured JSON."},
                {"role": "user", "content": "ALERT [CRITICAL]: Service 'payment-gateway' error"}
            ],
            "temperature": 0.1,
            "stream": True
        }

        resp = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=payload
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")

        chunks = resp.text.split("\n\n")
        assert any("data: [DONE]" in c for c in chunks)
        assert any("payment-gateway" in c for c in chunks)
