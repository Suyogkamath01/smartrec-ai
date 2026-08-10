"""At-least-once event consumption with bounded retry/dead-letter handling."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from smartrec_ai.streaming.backends import EventStream
from smartrec_ai.streaming.events import InteractionEvent


@dataclass(frozen=True, slots=True)
class ConsumerBatch:
    """Outcome of one bounded polling operation."""

    processed: tuple[InteractionEvent, ...]
    retried: tuple[InteractionEvent, ...]
    dead_lettered: tuple[InteractionEvent, ...]
    errors: tuple[str, ...]


class EventConsumer:
    """Consume events exactly once per process when handlers are idempotent.

    The transport is at-least-once. Repository-level event-id deduplication
    makes retries safe, while a bounded retry count prevents a poison event from
    blocking the entire stream forever.
    """

    def __init__(
        self,
        stream: EventStream,
        handler: Callable[[InteractionEvent], Any],
        max_retries: int = 3,
        batch_size: int = 100,
    ) -> None:
        if max_retries < 1 or batch_size < 1:
            raise ValueError("max_retries and batch_size must be positive")
        self.stream = stream
        self.handler = handler
        self.max_retries = max_retries
        self.batch_size = batch_size
        self.offset = stream.initial_offset
        self._attempts: dict[str, int] = {}
        self.processed_count = 0
        self.retry_count = 0
        self.dead_letter_count = 0
        self.error_count = 0

    def poll(self, limit: int | None = None) -> ConsumerBatch:
        """Process at most ``limit`` records and advance acknowledged offsets."""

        records = self.stream.read(self.offset, limit or self.batch_size)
        processed: list[InteractionEvent] = []
        retried: list[InteractionEvent] = []
        dead_lettered: list[InteractionEvent] = []
        errors: list[str] = []
        for record in records:
            try:
                self.handler(record.event)
            except Exception as exc:  # noqa: BLE001 - poison-event isolation boundary
                error = f"{record.event.event_id}: {type(exc).__name__}: {exc}"
                errors.append(error)
                self.error_count += 1
                attempts = self._attempts.get(record.event.event_id, 0) + 1
                self._attempts[record.event.event_id] = attempts
                if attempts < self.max_retries:
                    retried.append(record.event)
                    self.retry_count += 1
                    break
                dead_lettered.append(record.event)
                self.dead_letter_count += 1
                self._attempts.pop(record.event.event_id, None)
                self.offset = record.offset
                continue
            self._attempts.pop(record.event.event_id, None)
            self.offset = record.offset
            processed.append(record.event)
            self.processed_count += 1
        return ConsumerBatch(tuple(processed), tuple(retried), tuple(dead_lettered), tuple(errors))

    def drain(self, max_batches: int = 1_000) -> ConsumerBatch:
        """Drain available local events without an unbounded loop."""

        processed: list[InteractionEvent] = []
        retried: list[InteractionEvent] = []
        dead_lettered: list[InteractionEvent] = []
        errors: list[str] = []
        for _ in range(max_batches):
            batch = self.poll()
            processed.extend(batch.processed)
            retried.extend(batch.retried)
            dead_lettered.extend(batch.dead_lettered)
            errors.extend(batch.errors)
            if not batch.processed and not batch.dead_lettered and not batch.retried:
                break
        return ConsumerBatch(tuple(processed), tuple(retried), tuple(dead_lettered), tuple(errors))

    def stats(self) -> dict[str, int | str]:
        return {
            "offset": self.offset,
            "processed": self.processed_count,
            "retries": self.retry_count,
            "dead_lettered": self.dead_letter_count,
            "errors": self.error_count,
        }
