"""Tests for optional shared-state adapters without requiring Redis locally."""

from __future__ import annotations

import json

from app.services.storage import RedisFixedWindowRateLimiter, RedisTTLCache


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str | int] = {}
        self.expiries: dict[str, int] = {}

    def get(self, key: str):
        return self.values.get(key)

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.values[key] = value
        self.expiries[key] = ttl

    def scan_iter(self, match: str, count: int = 500):
        del count
        prefix = match.removesuffix("*")
        return (key for key in self.values if key.startswith(prefix))

    def delete(self, *keys: str) -> None:
        for key in keys:
            self.values.pop(key, None)

    def incr(self, key: str) -> int:
        self.values[key] = int(self.values.get(key, 0)) + 1
        return int(self.values[key])

    def expire(self, key: str, ttl: int) -> None:
        self.expiries[key] = ttl


def test_redis_cache_serialises_values_and_invalidates_scoped_keys() -> None:
    client = FakeRedis()
    cache = RedisTTLCache(ttl_seconds=30, key_prefix="test", client=client)
    value = [{"item_id": 7, "score": 0.5}]
    cache.set("user:1:k=5", value)

    assert json.loads(client.values["test:recommendation:user:1:k=5"]) == value
    assert cache.get("user:1:k=5") == value
    cache.invalidate_user(1)
    assert cache.get("user:1:k=5") is None
    assert cache.stats()["backend"] == "redis"


def test_redis_rate_limiter_is_atomic_per_window_key() -> None:
    client = FakeRedis()
    limiter = RedisFixedWindowRateLimiter(2, key_prefix="test", client=client)

    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is True
    assert limiter.allow("client-a") is False
