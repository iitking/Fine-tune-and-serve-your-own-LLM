"""
Unit Tests for Response Cache
"""

import time
import pytest
from src.serve.gateway.cache import ResponseCache, compute_cache_key


def test_cache_key_determinism():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Extract JSON from text."}
    ]
    key1 = compute_cache_key("my-llm", messages, 0.7, 512)
    key2 = compute_cache_key("my-llm", messages, 0.7, 512)
    assert key1 == key2

    # Different temperature yields distinct key
    key3 = compute_cache_key("my-llm", messages, 0.2, 512)
    assert key1 != key3


def test_response_cache_hit_and_expiration():
    cache = ResponseCache(ttl_seconds=1, max_entries=5)
    key = "test-hash-key"
    val = {"id": "chatcmpl-123", "choices": [{"message": {"content": "Hello"}}]}

    assert cache.get(key) is None

    cache.set(key, val)
    cached = cache.get(key)
    assert cached is not None
    assert cached["id"] == "chatcmpl-123"

    # Wait for TTL to expire
    time.sleep(1.1)
    assert cache.get(key) is None
