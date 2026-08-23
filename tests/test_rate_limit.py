"""
Unit Tests for Sliding Window Rate Limiter
"""

import pytest
import asyncio
from src.serve.gateway.rate_limit import SlidingWindowRateLimiter


@pytest.mark.asyncio
async def test_sliding_window_burst_and_rejection():
    limiter = SlidingWindowRateLimiter(requests_per_minute=3, burst_limit=1)
    client_id = "test-user-123"

    # First 4 requests (3 + 1 burst) should be allowed
    for i in range(4):
        allowed, remaining, reset_sec = await limiter.check_rate_limit(client_id)
        assert allowed is True
        assert remaining == (3 - i)

    # 5th request should be rejected (HTTP 429)
    allowed, remaining, reset_sec = await limiter.check_rate_limit(client_id)
    assert allowed is False
    assert remaining == 0
    assert reset_sec > 0


@pytest.mark.asyncio
async def test_distinct_client_isolation():
    limiter = SlidingWindowRateLimiter(requests_per_minute=2, burst_limit=0)
    user_a = "user-a"
    user_b = "user-b"

    # Exhaust user A
    await limiter.check_rate_limit(user_a)
    await limiter.check_rate_limit(user_a)
    allowed_a, _, _ = await limiter.check_rate_limit(user_a)
    assert allowed_a is False

    # User B should still be allowed
    allowed_b, remaining_b, _ = await limiter.check_rate_limit(user_b)
    assert allowed_b is True
    assert remaining_b == 1
