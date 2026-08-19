"""Unit tests for event generation, local transport, and consumer semantics."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from smartrec_ai.streaming import (
    EventConsumer,
    EventGeneratorConfig,
    InteractionEvent,
    InteractionEventGenerator,
    LocalEventStream,
)


def test_event_generator_is_deterministic_and_contextual() -> None:
    config = EventGeneratorConfig(
        seed=7,
        session_length=2,
        start_time=datetime(2025, 2, 1, tzinfo=UTC),
    )
    first = InteractionEventGenerator(config).generate(20, [1, 2], [10, 11, 12])
    second = InteractionEventGenerator(config).generate(20, [1, 2], [10, 11, 12])

    assert first == second
    assert len(first) == 20
    assert all(event.source == "simulator" for event in first)
    assert all(event.context["simulated"] is True for event in first)
    assert [event.timestamp for event in first] == sorted(event.timestamp for event in first)
    assert len({event.event_id for event in first}) == len(first)


def test_local_stream_is_replayable_with_ordered_offsets() -> None:
    events = InteractionEventGenerator(EventGeneratorConfig(seed=3)).generate(3, [1], [10, 11])
    stream = LocalEventStream(max_events=10)
    records = [stream.publish(event) for event in events]

    replay = stream.read("-1", limit=10)
    incremental = stream.read(records[0].offset, limit=10)

    assert [record.offset for record in records] == ["0", "1", "2"]
    assert [record.event.event_id for record in replay] == [event.event_id for event in events]
    assert [record.event.event_id for record in incremental] == [
        events[1].event_id,
        events[2].event_id,
    ]
    assert stream.stats("-1")["pending"] == 3


def test_consumer_retries_transient_failure_without_skipping_event() -> None:
    event = InteractionEventGenerator(EventGeneratorConfig(seed=4)).generate(1, [1], [10])[0]
    stream = LocalEventStream()
    stream.publish(event)
    attempts = 0

    def handler(value: InteractionEvent) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient")
        assert value.event_id == event.event_id

    consumer = EventConsumer(stream, handler, max_retries=3, batch_size=1)
    first = consumer.poll()
    second = consumer.poll()

    assert first.retried == (event,)
    assert second.processed == (event,)
    assert consumer.stats()["retries"] == 1
    assert consumer.stats()["processed"] == 1


def test_consumer_dead_letters_poison_event_after_bounded_retries() -> None:
    event = InteractionEventGenerator(EventGeneratorConfig(seed=5)).generate(1, [1], [10])[0]
    stream = LocalEventStream()
    stream.publish(event)
    consumer = EventConsumer(
        stream, lambda _: (_ for _ in ()).throw(ValueError("poison")), max_retries=2
    )

    first = consumer.poll()
    second = consumer.poll()

    assert first.retried == (event,)
    assert second.dead_lettered == (event,)
    assert consumer.stats()["dead_lettered"] == 1


def test_event_schema_rejects_naive_timestamps() -> None:
    with pytest.raises(ValueError):
        InteractionEvent(
            event_id="event-1234",
            user_id=1,
            item_id=10,
            event_type="view",
            timestamp=datetime(2025, 1, 1),
        )
