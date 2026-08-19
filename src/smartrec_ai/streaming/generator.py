"""Deterministic behavioural event simulation for local research and demos."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from smartrec_ai.streaming.events import EventType, InteractionEvent


@dataclass(frozen=True, slots=True)
class EventGeneratorConfig:
    """Controls for reproducible event generation."""

    seed: int = 42
    session_length: int = 5
    start_time: datetime = datetime(2025, 1, 1, tzinfo=UTC)


class InteractionEventGenerator:
    """Generate plausible view/click/like/save/purchase/watch/rating events."""

    event_types: tuple[EventType, ...] = (
        "view",
        "click",
        "like",
        "save",
        "purchase",
        "watch",
        "rating",
    )
    event_probabilities = np.asarray([0.48, 0.22, 0.10, 0.07, 0.03, 0.07, 0.03])
    devices = ("web", "ios", "android", "tablet")

    def __init__(self, config: EventGeneratorConfig | None = None) -> None:
        self.config = config or EventGeneratorConfig()
        if self.config.start_time.tzinfo is None:
            raise ValueError("start_time must include a timezone")
        if self.config.session_length < 1:
            raise ValueError("session_length must be positive")

    def generate(
        self,
        count: int,
        user_ids: Sequence[int] | Iterable[int],
        item_ids: Sequence[int] | Iterable[int],
    ) -> list[InteractionEvent]:
        """Generate a deterministic event list with monotonic simulated time."""

        if count < 0:
            raise ValueError("count must be non-negative")
        users = tuple(sorted({int(value) for value in user_ids if int(value) > 0}))
        items = tuple(sorted({int(value) for value in item_ids if int(value) > 0}))
        if count and (not users or not items):
            raise ValueError("non-empty user_ids and item_ids are required")
        rng = np.random.default_rng(self.config.seed)
        events: list[InteractionEvent] = []
        for index in range(count):
            user_id = int(rng.choice(users))
            item_id = int(rng.choice(items))
            event_type = self.event_types[
                int(rng.choice(len(self.event_types), p=self.event_probabilities))
            ]
            session_number = index // self.config.session_length
            session_id = f"sim-{user_id}-{session_number}"
            timestamp = self.config.start_time.astimezone(UTC) + timedelta(seconds=index)
            event_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"smartrec-ai:{self.config.seed}:{index}:{user_id}:{item_id}:{event_type}",
                )
            )
            context = {
                "device": self.devices[int(rng.choice(len(self.devices)))],
                "hour": timestamp.hour,
                "day_of_week": timestamp.weekday(),
                "simulated": True,
            }
            events.append(
                InteractionEvent(
                    event_id=event_id,
                    user_id=user_id,
                    item_id=item_id,
                    event_type=event_type,
                    timestamp=timestamp,
                    session_id=session_id,
                    rating=float(rng.integers(1, 6)) if event_type == "rating" else None,
                    watch_time_seconds=(
                        float(rng.integers(15, 3_601)) if event_type == "watch" else None
                    ),
                    context=context,
                    source="simulator",
                )
            )
        return events
