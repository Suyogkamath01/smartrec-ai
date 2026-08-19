"""Public FastAPI request and response contracts.

The API schema deliberately keeps event payloads explicit and bounded.  This
prevents malformed or unexpectedly large client payloads from reaching the
model-serving layer while leaving room for contextual features.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

EventType = Literal["view", "click", "like", "save", "purchase", "watch", "rating"]
FeedbackType = Literal[
    "impression",
    "skip",
    "not_interested",
    "like",
    "save",
    "purchase",
    "rating",
]


class StrictSchema(BaseModel):
    """Reject misspelled fields at the service boundary."""

    model_config = ConfigDict(extra="forbid")


class UserCreate(StrictSchema):
    """Create a privacy-minimised user profile."""

    user_id: int | None = Field(default=None, gt=0)
    preferred_genres: list[str] = Field(default_factory=list, max_length=20)
    onboarding_item_ids: list[int] = Field(default_factory=list, max_length=50)

    @field_validator("preferred_genres")
    @classmethod
    def normalise_genres(cls, values: list[str]) -> list[str]:
        return sorted({value.strip().lower() for value in values if value.strip()})


class UserResponse(StrictSchema):
    """User resource returned after creation."""

    user_id: int
    preferred_genres: list[str]
    created_at: datetime


class ItemCreate(StrictSchema):
    """Register catalogue metadata used by retrieval and explanations."""

    item_id: int = Field(gt=0)
    title: str = Field(min_length=1, max_length=500)
    genres: list[str] = Field(default_factory=list, max_length=50)
    text: str | None = Field(default=None, max_length=10_000)

    @field_validator("title", "text")
    @classmethod
    def reject_control_characters(cls, value: str | None) -> str | None:
        if value is not None and any(
            ord(character) < 32 and character not in "\t\n" for character in value
        ):
            raise ValueError("text contains unsupported control characters")
        return value.strip() if value is not None else value

    @field_validator("genres")
    @classmethod
    def normalise_item_genres(cls, values: list[str]) -> list[str]:
        return sorted({value.strip().lower() for value in values if value.strip()})


class ItemResponse(StrictSchema):
    """Catalogue item resource."""

    item_id: int
    title: str
    genres: list[str]
    text: str | None
    created_at: datetime


class InteractionCreate(StrictSchema):
    """Validated behavioural event accepted by the online feature layer."""

    user_id: int = Field(gt=0)
    item_id: int = Field(gt=0)
    event_type: EventType
    timestamp: datetime | None = None
    session_id: str | None = Field(default=None, min_length=1, max_length=128)
    rating: float | None = Field(default=None, ge=0, le=5)
    watch_time_seconds: float | None = Field(default=None, ge=0, le=86_400)
    context: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp")
    @classmethod
    def require_timezone(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        return value.astimezone(UTC) if value is not None else value


class InteractionResponse(StrictSchema):
    """Acknowledgement returned after an event is persisted."""

    event_id: str
    accepted: bool
    user_id: int
    item_id: int
    event_type: EventType
    recorded_at: datetime


class FeedbackCreate(StrictSchema):
    """Explicit feedback used to invalidate cache and update online state."""

    user_id: int = Field(gt=0)
    item_id: int = Field(gt=0)
    feedback_type: FeedbackType
    value: float | bool | None = None
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


class ExplanationPayload(StrictSchema):
    """Grounded explanation with raw model evidence preserved for auditability."""

    primary_reason: str
    supporting_evidence: dict[str, Any] = Field(default_factory=dict)
    contribution_score: float | None = None
    raw_model_explanation: dict[str, Any] = Field(default_factory=dict)


class RecommendationItem(StrictSchema):
    """One ranked item returned by retrieval and reranking."""

    item_id: int
    rank: int = Field(gt=0)
    score: float
    title: str | None = None
    genres: list[str] = Field(default_factory=list)
    explanation: ExplanationPayload | None = None


class RecommendationResponse(StrictSchema):
    """Personalised or trending recommendation response."""

    request_id: str
    user_id: int | None
    recommendations: list[RecommendationItem]
    model_version: str
    generated_at: datetime
    cache_hit: bool


class SessionRecommendationResponse(StrictSchema):
    """Session-scoped recommendation response."""

    request_id: str
    session_id: str
    recommendations: list[RecommendationItem]
    model_version: str
    generated_at: datetime
    cache_hit: bool


class ExplanationResponse(StrictSchema):
    """Standalone explanation response."""

    request_id: str
    user_id: int
    item_id: int
    model_version: str
    explanation: ExplanationPayload


class ModelInfo(StrictSchema):
    """Model registry metadata exposed for operational inspection."""

    name: str
    version: str
    active: bool
    artifact: str | None = None
    fitted: bool


class ModelsResponse(StrictSchema):
    """Active model and discovered artifacts."""

    request_id: str
    active_model: ModelInfo
    available_models: list[ModelInfo]


class MetricsSummary(StrictSchema):
    """Low-cardinality operational snapshot for the dashboard."""

    request_id: str
    users: int
    items: int
    interactions: int
    feedback_events: int
    sessions: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    model_name: str
    model_version: str


class StreamStatusResponse(StrictSchema):
    """Transport, consumer, and recommendation-refresh health."""

    request_id: str
    backend: str
    published: int
    read: int
    buffered: int
    pending: int
    offset: str
    processed: int
    retries: int
    dead_lettered: int
    errors: int
    refresh_pending_users: int
    refresh_pending_sessions: int
    refresh_total_triggers: int


class StreamProcessResponse(StrictSchema):
    """Result of explicitly draining the local or Redis-backed consumer."""

    request_id: str
    processed: int
    retried: int
    dead_lettered: int
    errors: list[str]


class MonitoringSnapshotResponse(StrictSchema):
    """Windowed recommendation-health and runtime monitoring snapshot."""

    request_id: str
    snapshot: dict[str, Any]


class MonitoringDriftResponse(StrictSchema):
    """Statistical feature-drift report with sample-size and provenance fields."""

    request_id: str
    report: dict[str, Any]
