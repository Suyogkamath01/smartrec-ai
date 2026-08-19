"""Local and optional Redis Streams backends.

The local backend is append-only and replayable, making it suitable for a
deterministic CPU demo. Redis is an optional shared transport for multi-process
development; importing this module does not require the Redis package.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

from smartrec_ai.streaming.events import InteractionEvent


@dataclass(frozen=True, slots=True)
class StreamRecord:
    """Transport record with a backend-specific monotonically ordered offset."""

    offset: str
    event: InteractionEvent
    published_at: datetime


class EventStream(Protocol):
    """Minimal append/read contract consumed by the online event processor."""

    @property
    def initial_offset(self) -> str:
        """Return the offset from which a new consumer should read."""

    def publish(self, event: InteractionEvent) -> StreamRecord:
        """Append one event and return its stream record."""

    def read(self, after_offset: str, limit: int = 100) -> list[StreamRecord]:
        """Read events after an acknowledged consumer offset."""

    def stats(self, after_offset: str | None = None) -> dict[str, int | str]:
        """Return low-cardinality transport statistics."""


class LocalEventStream:
    """Thread-safe append-only in-memory stream with deterministic offsets."""

    def __init__(self, max_events: int = 100_000) -> None:
        if max_events < 1:
            raise ValueError("max_events must be positive")
        self.max_events = max_events
        self._records: list[StreamRecord] = []
        self._published = 0
        self._read = 0
        self._lock = threading.RLock()

    @property
    def initial_offset(self) -> str:
        return "-1"

    def publish(self, event: InteractionEvent) -> StreamRecord:
        with self._lock:
            record = StreamRecord(
                offset=str(self._published),
                event=event,
                published_at=datetime.now(UTC),
            )
            self._published += 1
            self._records.append(record)
            if len(self._records) > self.max_events:
                self._records.pop(0)
            return record

    def read(self, after_offset: str, limit: int = 100) -> list[StreamRecord]:
        if limit < 1:
            return []
        try:
            minimum_offset = int(after_offset)
        except ValueError as exc:
            raise ValueError(f"invalid local stream offset: {after_offset}") from exc
        with self._lock:
            records = [record for record in self._records if int(record.offset) > minimum_offset]
            selected = records[:limit]
            self._read += len(selected)
            return selected

    def stats(self, after_offset: str | None = None) -> dict[str, int | str]:
        with self._lock:
            pending = len(self._records)
            if after_offset is not None:
                try:
                    pending = sum(
                        int(record.offset) > int(after_offset) for record in self._records
                    )
                except ValueError:
                    pending = 0
            value: dict[str, int | str] = {
                "backend": "local",
                "published": self._published,
                "read": self._read,
                "buffered": len(self._records),
                "pending": pending,
            }
            return value


class RedisEventStream:
    """Optional Redis Streams adapter using XADD/XREAD semantics."""

    def __init__(self, url: str, stream_name: str = "smartrec:events") -> None:
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Redis streaming requires the 'redis' extra") from exc
        self.stream_name = stream_name
        self._client: Any = redis.Redis.from_url(url, decode_responses=True)
        self._published = 0
        self._read = 0

    @property
    def initial_offset(self) -> str:
        return "0-0"

    def publish(self, event: InteractionEvent) -> StreamRecord:
        offset = str(self._client.xadd(self.stream_name, {"event": event.model_dump_json()}))
        self._published += 1
        return StreamRecord(offset, event, datetime.now(UTC))

    def read(self, after_offset: str, limit: int = 100) -> list[StreamRecord]:
        if limit < 1:
            return []
        batches = self._client.xread({self.stream_name: after_offset}, count=limit, block=1)
        records: list[StreamRecord] = []
        for _, entries in batches:
            for offset, fields in entries:
                payload = fields.get("event")
                if payload is None:
                    continue
                records.append(
                    StreamRecord(
                        offset=str(offset),
                        event=InteractionEvent.model_validate_json(payload),
                        published_at=datetime.now(UTC),
                    )
                )
        self._read += len(records)
        return records

    def stats(self, after_offset: str | None = None) -> dict[str, int | str]:
        del after_offset
        value: dict[str, int | str] = {
            "backend": "redis",
            "published": self._published,
            "read": self._read,
            "buffered": int(self._client.xlen(self.stream_name)),
            "pending": int(self._client.xlen(self.stream_name)),
        }
        return value
