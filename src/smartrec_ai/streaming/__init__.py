"""Canonical event schemas, generators, consumers, and stream backends."""

from smartrec_ai.streaming.backends import (
    EventStream,
    LocalEventStream,
    RedisEventStream,
    StreamRecord,
)
from smartrec_ai.streaming.consumer import ConsumerBatch, EventConsumer
from smartrec_ai.streaming.events import EventType, InteractionEvent
from smartrec_ai.streaming.generator import EventGeneratorConfig, InteractionEventGenerator

__all__ = [
    "ConsumerBatch",
    "EventConsumer",
    "EventGeneratorConfig",
    "EventStream",
    "EventType",
    "InteractionEvent",
    "InteractionEventGenerator",
    "LocalEventStream",
    "RedisEventStream",
    "StreamRecord",
]
