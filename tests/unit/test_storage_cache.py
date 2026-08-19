"""Tests for bounded cache eviction and hit/miss accounting."""

from __future__ import annotations

from app.services.storage import InMemoryTTLCache


def test_cache_evicts_oldest_entry_at_capacity() -> None:
    cache = InMemoryTTLCache(ttl_seconds=30, max_entries=2)
    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.get("a") == 1  # Mark a as recently used.
    cache.set("c", 3)

    assert cache.get("b") is None
    assert cache.get("a") == 1
    assert cache.get("c") == 3
    assert cache.stats()["entries"] == 2
