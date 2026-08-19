"""Canonical interaction events shared by generators, transports, and consumers."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EventType = Literal["view", "click", "like", "save", "purchase", "watch", "rating"]


class InteractionEvent(BaseModel):
    """Versioned, validated event envelope for online recommendation updates."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0", pattern=r"^\d+\.\d+$")
    event_id: str = Field(min_length=8, max_length=128)
    user_id: int = Field(gt=0)
    item_id: int = Field(gt=0)
    event_type: EventType
    timestamp: datetime
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    rating: float | None = Field(default=None, ge=0, le=5)
    watch_time_seconds: float | None = Field(default=None, ge=0, le=86_400)
    context: dict[str, Any] = Field(default_factory=dict, max_length=50)
    source: Literal["api", "simulator", "replay", "test"] = "api"

    @field_validator("timestamp")
    @classmethod
    def normalise_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        return value.astimezone(UTC)

    @field_validator("event_id", "session_id")
    @classmethod
    def reject_control_characters(cls, value: str | None) -> str | None:
        if value is not None and any(ord(character) < 32 for character in value):
            raise ValueError("identifiers cannot contain control characters")
        return value
