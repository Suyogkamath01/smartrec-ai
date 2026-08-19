"""Online event transport, consumption, profile updates, and refresh triggers."""

from __future__ import annotations

import threading
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from app.services.metrics import (
    STREAM_DEAD_LETTERS,
    STREAM_ERRORS,
    STREAM_PENDING,
    STREAM_PROCESSED,
    STREAM_PUBLISHED,
    STREAM_REFRESHES,
)
from app.services.recommendation import ModelService
from app.services.storage import InMemoryRepository, InteractionRecord, utc_now
from smartrec_ai.config import StreamingSettings
from smartrec_ai.monitoring.service import RuntimeMonitoringService
from smartrec_ai.streaming import ConsumerBatch, EventConsumer, EventStream, InteractionEvent


@dataclass(frozen=True, slots=True)
class RefreshSnapshot:
    """Pending and cumulative recommendation refresh work."""

    pending_users: tuple[int, ...]
    pending_sessions: tuple[str, ...]
    total_triggers: int


class RecommendationRefreshQueue:
    """Coalesce repeated user/session invalidations into refresh work items."""

    def __init__(self) -> None:
        self._users: set[int] = set()
        self._sessions: set[str] = set()
        self._total_triggers = 0
        self._lock = threading.Lock()

    def trigger(self, user_id: int, session_id: str | None) -> None:
        with self._lock:
            self._users.add(int(user_id))
            if session_id:
                self._sessions.add(str(session_id))
            self._total_triggers += 1
        STREAM_REFRESHES.inc()

    def drain(self) -> RefreshSnapshot:
        with self._lock:
            snapshot = RefreshSnapshot(
                tuple(sorted(self._users)),
                tuple(sorted(self._sessions)),
                self._total_triggers,
            )
            self._users.clear()
            self._sessions.clear()
            return snapshot

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "pending_users": len(self._users),
                "pending_sessions": len(self._sessions),
                "total_triggers": self._total_triggers,
            }


class EventStreamService:
    """Bridge API/simulator events to a replayable consumer pipeline."""

    def __init__(
        self,
        stream: EventStream,
        settings: StreamingSettings,
        repository: InMemoryRepository,
        recommender: ModelService,
        monitoring: RuntimeMonitoringService | None = None,
    ) -> None:
        self.stream = stream
        self.settings = settings
        self.repository = repository
        self.recommender = recommender
        self.monitoring = monitoring
        self.refresh_queue = RecommendationRefreshQueue()
        self._processed_records: dict[str, InteractionRecord] = {}
        self._lock = threading.RLock()
        self.consumer = EventConsumer(
            stream,
            handler=self._handle_event,
            max_retries=settings.max_retries,
            batch_size=settings.consumer_batch_size,
        )

    def _handle_event(self, event: InteractionEvent) -> InteractionRecord:
        record = self.recommender.apply_stream_event(event)
        if self.monitoring is not None:
            self.monitoring.record_event(event)
        self._processed_records[event.event_id] = record
        self.refresh_queue.trigger(event.user_id, event.session_id)
        STREAM_PROCESSED.labels(event.event_type).inc()
        return record

    @staticmethod
    def _event_from_payload(payload: Any) -> InteractionEvent:
        return InteractionEvent(
            event_id=str(uuid4()),
            user_id=payload.user_id,
            item_id=payload.item_id,
            event_type=payload.event_type,
            timestamp=payload.timestamp or utc_now(),
            session_id=payload.session_id,
            rating=payload.rating,
            watch_time_seconds=payload.watch_time_seconds,
            context=payload.context,
            source="api",
        )

    def ingest(self, payload: Any) -> InteractionRecord:
        """Publish and synchronously consume one API event."""

        event = self._event_from_payload(payload)
        with self._lock:
            if self.repository.get_user(event.user_id) is None:
                raise KeyError(f"unknown user {event.user_id}")
            if self.repository.get_item(event.item_id) is None:
                raise KeyError(f"unknown item {event.item_id}")
            self.stream.publish(event)
            STREAM_PUBLISHED.labels(event.event_type).inc()
            batch = self.consumer.poll(1)
            if event.event_id in {value.event_id for value in batch.processed}:
                return self._processed_records.pop(event.event_id)
            if batch.errors:
                STREAM_ERRORS.inc()
                if self.monitoring is not None:
                    self.monitoring.record_stream_error()
            raise RuntimeError(f"event was not processed: {event.event_id}")

    def publish_events(self, events: Iterable[InteractionEvent]) -> int:
        """Publish a batch for asynchronous/batch consumer processing."""

        count = 0
        with self._lock:
            for event in events:
                self.stream.publish(event)
                STREAM_PUBLISHED.labels(event.event_type).inc()
                count += 1
        return count

    def process_pending(self, max_batches: int = 1_000) -> ConsumerBatch:
        """Drain available events and expose consumer outcomes to operations."""

        with self._lock:
            batch = self.consumer.drain(max_batches=max_batches)
            if batch.errors:
                STREAM_ERRORS.inc(len(batch.errors))
                if self.monitoring is not None:
                    for _ in batch.errors:
                        self.monitoring.record_stream_error()
            if batch.dead_lettered:
                STREAM_DEAD_LETTERS.inc(len(batch.dead_lettered))
                if self.monitoring is not None:
                    for _ in batch.dead_lettered:
                        self.monitoring.record_stream_error(dead_letter=True)
            for event in batch.processed:
                self._processed_records.pop(event.event_id, None)
            return batch

    def status(self) -> dict[str, Any]:
        """Return a low-cardinality stream, consumer, and refresh snapshot."""

        value = {
            **self.stream.stats(self.consumer.offset),
            **self.consumer.stats(),
            **{"refresh_" + key: value for key, value in self.refresh_queue.stats().items()},
        }
        STREAM_PENDING.set(int(value.get("pending", 0)))
        return value
