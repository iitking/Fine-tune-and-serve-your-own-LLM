"""
Integration Tests for FastAPI Gateway
"""

import pytest
from httpx import AsyncClient, ASGITransport
from src.serve.gateway.main import app
from src.serve.gateway.auth import key_manager

API_KEY = "sk-prod-supersecretkey123"
ADMIN_KEY = "adm-masterkey999"


@pytest.mark.asyncio
async def test_health_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["gateway"] == "healthy"
        assert "upstream_engine" in data


@pytest.mark.asyncio
async def test_metrics_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/metrics")
        assert resp.status_code == 200
        assert b"llm_requests_total" in resp.content


@pytest.mark.asyncio
async def test_auth_unauthorized():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Request without header
        resp = await client.get("/v1/models")
        assert resp.status_code == 401

        # Request with invalid token
        resp = await client.get("/v1/models", headers={"Authorization": "Bearer invalid-token"})
        assert resp.status_code == 401


@pytest.mark.asyncio
async def test_auth_authorized():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/v1/models", headers={"Authorization": f"Bearer {API_KEY}"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["object"] == "list"
        assert len(data["data"]) >= 1


@pytest.mark.asyncio
async def test_feedback_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        payload = {
            "request_id": "req-test-99",
            "prompt": "Test prompt",
            "response": '{"test": true}',
            "rating": 1,
            "comment": "Accurate extraction"
        }
        resp = await client.post(
            "/feedback",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json=payload
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"


@pytest.mark.asyncio
async def test_admin_create_key():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Non-admin user should get 403
        bad_resp = await client.post(
            "/admin/keys",
            headers={"Authorization": f"Bearer {API_KEY}"},
            json={"label": "client-test", "tier": "standard"}
        )
        assert bad_resp.status_code == 403

        # Admin user should succeed
        ok_resp = await client.post(
            "/admin/keys",
            headers={"Authorization": f"Bearer {ADMIN_KEY}"},
            json={"label": "partner-co", "tier": "premium", "rate_limit_per_minute": 120}
        )
        assert ok_resp.status_code == 200
        created = ok_resp.json()
        assert created["status"] == "created"
        assert created["api_key"].startswith("sk-prem-")
