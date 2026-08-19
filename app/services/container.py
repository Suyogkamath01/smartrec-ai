"""Composition root for online services."""

from __future__ import annotations

from dataclasses import dataclass

from app.services.recommendation import ModelService
from app.services.storage import (
    FixedWindowRateLimiter,
    InMemoryRepository,
    InMemoryTTLCache,
    RateLimiter,
    RecommendationCache,
    RedisFixedWindowRateLimiter,
    RedisTTLCache,
)
from app.services.streaming import EventStreamService
from smartrec_ai.config import AppConfig
from smartrec_ai.monitoring.service import RuntimeMonitoringService
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.streaming import LocalEventStream, RedisEventStream


@dataclass(slots=True)
class ServiceContainer:
    """Application-scoped repositories, cache, limiter, and active model."""

    repository: InMemoryRepository
    cache: RecommendationCache
    rate_limiter: RateLimiter
    recommender: ModelService
    monitoring: RuntimeMonitoringService
    streaming: EventStreamService

    @classmethod
    def build(cls, config: AppConfig, paths: ProjectPaths) -> ServiceContainer:
        """Construct dependency-injected services for one process."""

        event_log = None
        if config.api.persist_events:
            from app.services.storage import JsonlEventLog

            event_log = JsonlEventLog(paths.interim / "api_events.jsonl")
        repository = InMemoryRepository(event_log=event_log)
        cache: RecommendationCache
        rate_limiter: RateLimiter
        if config.storage.shared_state_backend == "redis":
            cache = RedisTTLCache(
                ttl_seconds=config.api.cache_ttl_seconds,
                key_prefix=config.storage.redis_key_prefix,
                url=config.storage.redis_url,
            )
            rate_limiter = RedisFixedWindowRateLimiter(
                config.api.rate_limit_per_minute,
                key_prefix=config.storage.redis_key_prefix,
                url=config.storage.redis_url,
            )
        else:
            cache = InMemoryTTLCache(
                config.api.cache_ttl_seconds, max_entries=config.api.cache_max_entries
            )
            rate_limiter = FixedWindowRateLimiter(config.api.rate_limit_per_minute)
        recommender = ModelService(config, paths, repository, cache)
        monitoring = RuntimeMonitoringService(
            config, paths, catalogue_size=len(getattr(recommender.model, "item_ids", []))
        )
        stream = (
            LocalEventStream(max_events=config.streaming.max_events)
            if config.streaming.backend == "local"
            else RedisEventStream(config.streaming.redis_url, config.streaming.stream_name)
        )
        streaming = EventStreamService(
            stream, config.streaming, repository, recommender, monitoring=monitoring
        )
        return cls(
            repository=repository,
            cache=cache,
            rate_limiter=rate_limiter,
            recommender=recommender,
            monitoring=monitoring,
            streaming=streaming,
        )
