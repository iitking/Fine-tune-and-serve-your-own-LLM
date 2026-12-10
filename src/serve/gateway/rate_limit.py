"""
Rate Limiting Module
Implements a Sliding Window Token Bucket algorithm.
Supports:
1. Local in-memory async rate limiting (default, zero extra dependencies).
2. Distributed Redis-backed rate limiting when REDIS_URL is configured.
"""

import asyncio
import logging
import os
import time

from fastapi import HTTPException, status

logger = logging.getLogger(__name__)


class SlidingWindowRateLimiter:
    def __init__(self, requests_per_minute: int = 60, burst_limit: int = 10, redis_client=None):
        self.rpm = requests_per_minute
        self.burst = burst_limit
        self.window_seconds = 60.0
        self.redis = redis_client
        self._local_history: dict[str, list[float]] = {}
        self._lock = asyncio.Lock()

    async def check_rate_limit(self, client_id: str, rpm_override: int | None = None) -> tuple[bool, int, int]:
        """
        Checks if request from client_id is allowed.
        Returns: (allowed: bool, remaining: int, reset_seconds: int)
        """
        effective_rpm = rpm_override if rpm_override is not None else self.rpm
        limit_total = effective_rpm + self.burst
        now = time.time()
        cutoff = now - self.window_seconds

        # Check Redis if available
        if self.redis is not None:
            try:
                key = f"ratelimit:{client_id}"
                pipeline = self.redis.pipeline()
                pipeline.zremrangebyscore(key, 0, cutoff)
                pipeline.zadd(key, {str(now): now})
                pipeline.zcard(key)
                pipeline.expire(key, int(self.window_seconds) + 1)
                results = pipeline.execute()

                count = results[2]
                allowed = count <= limit_total
                remaining = max(0, limit_total - count)
                reset_seconds = int(self.window_seconds)
                return allowed, remaining, reset_seconds
            except Exception as e:
                logger.warning(f"Redis rate limiter failed: {e}. Falling back to in-memory store.")

        # Local in-memory sliding window
        async with self._lock:
            timestamps = self._local_history.get(client_id, [])
            # Evict timestamps older than 60 seconds
            timestamps = [t for t in timestamps if t > cutoff]

            if len(timestamps) >= limit_total:
                oldest = timestamps[0]
                reset_seconds = max(1, int(oldest + self.window_seconds - now))
                self._local_history[client_id] = timestamps
                return False, 0, reset_seconds

            timestamps.append(now)
            self._local_history[client_id] = timestamps
            remaining = limit_total - len(timestamps)
            reset_seconds = int(self.window_seconds)
            return True, remaining, reset_seconds


# Global rate limiter instance
_enabled = os.getenv("RATE_LIMIT_ENABLED", "true").lower() in ("true", "1", "yes")
_default_rpm = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
_default_burst = int(os.getenv("RATE_LIMIT_BURST", "10"))

rate_limiter = SlidingWindowRateLimiter(
    requests_per_minute=_default_rpm,
    burst_limit=_default_burst
)


async def enforce_rate_limit(client_id: str, rpm_override: int | None = None) -> dict[str, str]:
    """FastAPI dependency to enforce rate limit and return headers."""
    if not _enabled:
        return {}

    effective_rpm = rpm_override if rpm_override is not None else _default_rpm
    allowed, remaining, reset_sec = await rate_limiter.check_rate_limit(client_id, rpm_override=rpm_override)
    headers = {
        "X-RateLimit-Limit": str(effective_rpm + _default_burst),
        "X-RateLimit-Remaining": str(remaining),
        "X-RateLimit-Reset": str(reset_sec)
    }

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Try again in {reset_sec} seconds.",
            headers=headers
        )

    return headers
