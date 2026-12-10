"""
Prompt and Response Caching Module
Computes SHA-256 fingerprint of input prompt + parameters to serve repeated requests with 0 latency.
Supports:
1. In-memory LRU / TTL cache.
2. Distributed Redis cache.
"""

import hashlib
import json
import logging
import os
import time
from typing import Any

logger = logging.getLogger(__name__)


def compute_cache_key(model: str, messages: list, temperature: float, max_tokens: int) -> str:
    """Generates a deterministic SHA-256 hash for the request payload."""
    formatted_msgs = []
    for m in messages:
        if hasattr(m, "model_dump"):
            formatted_msgs.append(m.model_dump())
        elif hasattr(m, "dict"):
            formatted_msgs.append(m.dict())
        else:
            formatted_msgs.append(dict(m))

    payload_str = json.dumps({
        "model": model,
        "messages": formatted_msgs,
        "temperature": round(temperature, 2),
        "max_tokens": max_tokens
    }, sort_keys=True)
    return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(
        self,
        ttl_seconds: int = 3600,
        max_entries: int = 10000,
        redis_client=None,
        enabled: bool = True,
    ):
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self.redis = redis_client
        self.enabled = enabled
        self._memory_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def get(self, cache_key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        now = time.time()

        # Check Redis if available
        if self.redis is not None:
            try:
                cached = self.redis.get(f"llmcache:{cache_key}")
                if cached:
                    return json.loads(cached)
            except Exception as e:
                logger.warning(f"Redis cache lookup error: {e}")

        # Check In-Memory cache
        if cache_key in self._memory_cache:
            expires_at, response_data = self._memory_cache[cache_key]
            if now < expires_at:
                return response_data
            else:
                del self._memory_cache[cache_key]
        return None

    def set(self, cache_key: str, response_data: dict[str, Any]):
        if not self.enabled:
            return
        now = time.time()

        # Set Redis
        if self.redis is not None:
            try:
                self.redis.setex(f"llmcache:{cache_key}", self.ttl, json.dumps(response_data))
                return
            except Exception as e:
                logger.warning(f"Redis cache write error: {e}")

        # In-Memory eviction if full
        if len(self._memory_cache) >= self.max_entries:
            # Pop oldest key
            oldest_key = next(iter(self._memory_cache))
            del self._memory_cache[oldest_key]

        self._memory_cache[cache_key] = (now + self.ttl, response_data)


_cache_enabled = os.getenv("CACHE_ENABLED", "true").lower() in ("true", "1", "yes")
_ttl = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
_max_entries = int(os.getenv("CACHE_MAX_ENTRIES", "10000"))

response_cache = ResponseCache(ttl_seconds=_ttl, max_entries=_max_entries, enabled=_cache_enabled)
