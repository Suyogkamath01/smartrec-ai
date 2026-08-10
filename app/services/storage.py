"""Online storage and cache abstractions for the SmartRec API.

The default implementation is intentionally dependency-light: entities and
recent state live in a thread-safe process-local repository and events can be
appended to a JSONL audit log.  The interfaces are stable enough to swap in
PostgreSQL and Redis adapters for a multi-replica deployment without changing
route or model code.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from app.services.metrics import CACHE_ENTRIES, CACHE_HIT_RATE, RATE_LIMIT_KEYS
from smartrec_ai.logging import get_logger

LOGGER = get_logger(__name__)


def utc_now() -> datetime:
    """Return an aware UTC timestamp."""

    return datetime.now(UTC)


@dataclass(frozen=True, slots=True)
class UserRecord:
    """Minimal demographic-free user profile."""

    user_id: int
    preferred_genres: tuple[str, ...]
    onboarding_item_ids: tuple[int, ...]
    created_at: datetime


@dataclass(frozen=True, slots=True)
class ItemRecord:
    """Catalogue metadata required for serving and explanations."""

    item_id: int
    title: str
    genres: tuple[str, ...]
    text: str | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class InteractionRecord:
    """One accepted behavioural event."""

    event_id: str
    user_id: int
    item_id: int
    event_type: str
    timestamp: datetime
    session_id: str | None
    rating: float | None
    watch_time_seconds: float | None
    context: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    """One explicit feedback event."""

    feedback_id: str
    user_id: int
    item_id: int
    feedback_type: str
    value: float | bool | None
    session_id: str | None
    recorded_at: datetime


class EventLog(Protocol):
    """Append-only persistence contract for accepted online events."""

    def append(self, event: InteractionRecord | FeedbackRecord) -> None:
        """Persist an event for replay or audit."""


class RecommendationCache(Protocol):
    """Shared or process-local cache contract used by the model service."""

    def get(self, key: str) -> Any | None:
        """Return a cached value or ``None`` when it is absent or expired."""

    def set(self, key: str, value: Any) -> None:
        """Store a JSON-serialisable recommendation response."""

    def invalidate_user(self, user_id: int) -> None:
        """Invalidate all user-scoped recommendation keys."""

    def invalidate_session(self, session_id: str) -> None:
        """Invalidate all session-scoped recommendation keys."""

    def stats(self) -> dict[str, int | float | str]:
        """Return low-cardinality cache statistics."""


class RateLimiter(Protocol):
    """Process-local or distributed request admission contract."""

    def allow(self, key: str) -> bool:
        """Return whether the request is within the configured window."""


class JsonlEventLog:
    """Crash-tolerant local append-only event log for demo deployments."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: InteractionRecord | FeedbackRecord) -> None:
        payload = asdict(event)
        payload["event_kind"] = (
            "interaction" if isinstance(event, InteractionRecord) else "feedback"
        )
        for key, value in list(payload.items()):
            if isinstance(value, datetime):
                payload[key] = value.astimezone(UTC).isoformat()
        line = json.dumps(payload, separators=(",", ":"), sort_keys=True, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


class NullEventLog:
    """No-op event log used when persistence is explicitly disabled."""

    def append(self, event: InteractionRecord | FeedbackRecord) -> None:
        del event


class InMemoryRepository:
    """Thread-safe repository suitable for local demos and deterministic tests."""

    def __init__(self, event_log: EventLog | None = None, max_user_history: int = 200) -> None:
        if max_user_history < 1:
            raise ValueError("max_user_history must be positive")
        self.event_log = event_log or NullEventLog()
        self.max_user_history = max_user_history
        self._users: dict[int, UserRecord] = {}
        self._items: dict[int, ItemRecord] = {}
        self._interactions: list[InteractionRecord] = []
        self._interaction_by_id: dict[str, InteractionRecord] = {}
        self._feedback: list[FeedbackRecord] = []
        self._sessions: dict[str, list[int]] = {}
        self._profile_event_counts: dict[int, int] = {}
        self._profile_event_types: dict[int, dict[str, int]] = {}
        self._profile_item_counts: dict[int, dict[int, int]] = {}
        self._profile_category_counts: dict[int, dict[str, int]] = {}
        self._profile_last_seen: dict[int, datetime] = {}
        self._lock = threading.RLock()

    def register_user(
        self,
        user_id: int | None = None,
        preferred_genres: Iterable[str] = (),
        onboarding_item_ids: Iterable[int] = (),
    ) -> UserRecord:
        """Create a user without collecting sensitive demographic attributes."""

        with self._lock:
            resolved_id = int(user_id) if user_id is not None else max(self._users, default=0) + 1
            if resolved_id <= 0:
                raise ValueError("user_id must be positive")
            if resolved_id in self._users:
                raise KeyError(f"user {resolved_id} already exists")
            record = UserRecord(
                user_id=resolved_id,
                preferred_genres=tuple(
                    sorted(
                        {
                            str(value).strip().lower()
                            for value in preferred_genres
                            if str(value).strip()
                        }
                    )
                ),
                onboarding_item_ids=tuple(
                    sorted({int(value) for value in onboarding_item_ids if int(value) > 0})
                ),
                created_at=utc_now(),
            )
            self._users[resolved_id] = record
            return record

    def upsert_item(
        self,
        item_id: int,
        title: str,
        genres: Iterable[str] = (),
        text: str | None = None,
    ) -> ItemRecord:
        """Create or update non-sensitive catalogue metadata idempotently."""

        resolved_id = int(item_id)
        if resolved_id <= 0 or not title.strip():
            raise ValueError("item_id must be positive and title must be non-empty")
        with self._lock:
            created_at = self._items.get(
                resolved_id, ItemRecord(resolved_id, "", (), None, utc_now())
            ).created_at
            record = ItemRecord(
                item_id=resolved_id,
                title=title.strip(),
                genres=tuple(
                    sorted({str(value).strip().lower() for value in genres if str(value).strip()})
                ),
                text=text.strip() if text else None,
                created_at=created_at,
            )
            self._items[resolved_id] = record
            return record

    def get_user(self, user_id: int) -> UserRecord | None:
        with self._lock:
            return self._users.get(int(user_id))

    def get_item(self, item_id: int) -> ItemRecord | None:
        with self._lock:
            return self._items.get(int(item_id))

    def items(self, item_ids: Iterable[int] | None = None) -> list[ItemRecord]:
        with self._lock:
            if item_ids is None:
                values = list(self._items.values())
            else:
                selected = {int(item_id) for item_id in item_ids}
                values = [item for item_id, item in self._items.items() if item_id in selected]
            return sorted(values, key=lambda item: item.item_id)

    def record_interaction(
        self,
        user_id: int,
        item_id: int,
        event_type: str,
        timestamp: datetime | None = None,
        session_id: str | None = None,
        rating: float | None = None,
        watch_time_seconds: float | None = None,
        context: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> InteractionRecord:
        """Validate referential integrity and persist one interaction."""

        with self._lock:
            if event_id is not None and event_id in self._interaction_by_id:
                return self._interaction_by_id[event_id]
            if int(user_id) not in self._users:
                raise KeyError(f"unknown user {user_id}")
            if int(item_id) not in self._items:
                raise KeyError(f"unknown item {item_id}")
            event = InteractionRecord(
                event_id=str(uuid.uuid4()),
                user_id=int(user_id),
                item_id=int(item_id),
                event_type=str(event_type),
                timestamp=(timestamp or utc_now()).astimezone(UTC),
                session_id=session_id,
                rating=rating,
                watch_time_seconds=watch_time_seconds,
                context=dict(context or {}),
            )
            self._interactions.append(event)
            self._interaction_by_id[event.event_id] = event
            self._touch_session_locked(session_id, event.item_id)
            self._update_profile_locked(event)
            self.event_log.append(event)
            return event

    def _update_profile_locked(self, event: InteractionRecord) -> None:
        user_id = event.user_id
        self._profile_event_counts[user_id] = self._profile_event_counts.get(user_id, 0) + 1
        types = self._profile_event_types.setdefault(user_id, {})
        types[event.event_type] = types.get(event.event_type, 0) + 1
        items = self._profile_item_counts.setdefault(user_id, {})
        items[event.item_id] = items.get(event.item_id, 0) + 1
        genres = self._items[event.item_id].genres
        categories = self._profile_category_counts.setdefault(user_id, {})
        for genre in genres:
            categories[genre] = categories.get(genre, 0) + 1
        self._profile_last_seen[user_id] = event.timestamp

    def record_feedback(
        self,
        user_id: int,
        item_id: int,
        feedback_type: str,
        value: float | bool | None = None,
        session_id: str | None = None,
    ) -> FeedbackRecord:
        """Persist explicit feedback for audit and later online learning."""

        with self._lock:
            if int(user_id) not in self._users:
                raise KeyError(f"unknown user {user_id}")
            if int(item_id) not in self._items:
                raise KeyError(f"unknown item {item_id}")
            feedback = FeedbackRecord(
                feedback_id=str(uuid.uuid4()),
                user_id=int(user_id),
                item_id=int(item_id),
                feedback_type=str(feedback_type),
                value=value,
                session_id=session_id,
                recorded_at=utc_now(),
            )
            self._feedback.append(feedback)
            self.event_log.append(feedback)
            return feedback

    def _touch_session_locked(self, session_id: str | None, item_id: int) -> None:
        if not session_id:
            return
        sequence = self._sessions.setdefault(str(session_id), [])
        sequence.append(int(item_id))
        del sequence[: -self.max_user_history]

    def register_session(self, session_id: str, item_ids: Iterable[int] = ()) -> list[int]:
        """Seed a session with known catalogue items."""

        with self._lock:
            sequence = [int(item_id) for item_id in item_ids if int(item_id) in self._items]
            self._sessions[str(session_id)] = sequence[-self.max_user_history :]
            return list(self._sessions[str(session_id)])

    def session_history(self, session_id: str) -> list[int]:
        with self._lock:
            return list(self._sessions.get(str(session_id), []))

    def user_history(self, user_id: int) -> list[int]:
        with self._lock:
            values = [
                event.item_id for event in self._interactions if event.user_id == int(user_id)
            ]
            return values[-self.max_user_history :]

    def profile_snapshot(self, user_id: int) -> dict[str, Any]:
        """Return online behavioural aggregates without sensitive attributes."""

        with self._lock:
            resolved_id = int(user_id)
            item_counts = self._profile_item_counts.get(resolved_id, {})
            category_counts = self._profile_category_counts.get(resolved_id, {})
            last_seen = self._profile_last_seen.get(resolved_id)
            return {
                "user_id": resolved_id,
                "total_events": self._profile_event_counts.get(resolved_id, 0),
                "event_type_counts": dict(self._profile_event_types.get(resolved_id, {})),
                "item_interaction_counts": dict(sorted(item_counts.items())),
                "category_counts": dict(sorted(category_counts.items())),
                "last_seen": last_seen.isoformat() if last_seen else None,
                "recent_item_ids": self.user_history(resolved_id),
            }

    def interaction_count_for_item(self, item_id: int) -> int:
        with self._lock:
            return sum(event.item_id == int(item_id) for event in self._interactions)

    def snapshot(self) -> dict[str, int]:
        """Return low-cardinality operational counts."""

        with self._lock:
            return {
                "users": len(self._users),
                "items": len(self._items),
                "interactions": len(self._interactions),
                "feedback_events": len(self._feedback),
                "sessions": len(self._sessions),
            }

    def bootstrap_catalog(self, item_ids: Iterable[int], metadata_path: Path | None = None) -> int:
        """Load known item metadata, falling back to deterministic titles."""

        wanted = {int(item_id) for item_id in item_ids if int(item_id) > 0}
        metadata: dict[int, tuple[str, tuple[str, ...]]] = {}
        if metadata_path is not None and metadata_path.exists():
            import csv

            with metadata_path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    try:
                        item_id = int(row["movieId"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if item_id in wanted:
                        genres = tuple(
                            sorted(
                                genre.lower()
                                for genre in str(row.get("genres", "")).split("|")
                                if genre and genre != "(no genres listed)"
                            )
                        )
                        metadata[item_id] = (str(row.get("title", f"Item {item_id}")), genres)
        for item_id in sorted(wanted):
            title, genres = metadata.get(item_id, (f"Item {item_id}", ()))
            self.upsert_item(item_id, title, genres)
        LOGGER.info("catalog_bootstrapped", item_count=len(wanted), metadata_count=len(metadata))
        return len(wanted)


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    value: Any
    expires_at: float


class InMemoryTTLCache:
    """Bounded-by-invalidation TTL cache with operational hit/miss counters."""

    def __init__(self, ttl_seconds: int = 30, max_entries: int = 10_000) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative")
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.expires_at <= time.monotonic():
                if entry is not None:
                    self._entries.pop(key, None)
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return entry.value

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds == 0:
            return
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = _CacheEntry(value, time.monotonic() + self.ttl_seconds)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def invalidate_user(self, user_id: int) -> None:
        prefix = f"user:{int(user_id)}:"
        with self._lock:
            for key in [key for key in self._entries if key.startswith(prefix)]:
                self._entries.pop(key, None)

    def invalidate_session(self, session_id: str) -> None:
        prefix = f"session:{session_id}:"
        with self._lock:
            for key in [key for key in self._entries if key.startswith(prefix)]:
                self._entries.pop(key, None)

    def stats(self) -> dict[str, int | float | str]:
        with self._lock:
            total = self._hits + self._misses
            value: dict[str, int | float | str] = {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total else 0.0,
                "entries": len(self._entries),
            }
            CACHE_ENTRIES.set(float(value["entries"]))
            CACHE_HIT_RATE.set(float(value["hit_rate"]))
            return value


class RedisTTLCache:
    """Redis-backed shared TTL cache for multi-replica serving.

    Redis is imported lazily so the deterministic demo does not require a
    running service or the optional ``services`` dependency group. Values are
    JSON encoded because recommendation responses are intentionally composed
    of primitive API fields rather than arbitrary Python objects.
    """

    def __init__(
        self,
        ttl_seconds: int = 30,
        key_prefix: str = "smartrec",
        url: str = "redis://localhost:6379/0",
        client: Any | None = None,
    ) -> None:
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative")
        if not key_prefix.strip():
            raise ValueError("key_prefix must be non-empty")
        self.ttl_seconds = ttl_seconds
        self.key_prefix = key_prefix.strip()
        self._client = client or self._build_client(url)
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    @staticmethod
    def _build_client(url: str) -> Any:
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Redis shared state requires the 'services' extra") from exc
        return redis.Redis.from_url(url, decode_responses=True)

    def _key(self, key: str) -> str:
        return f"{self.key_prefix}:recommendation:{key}"

    def get(self, key: str) -> Any | None:
        value = self._client.get(self._key(key))
        with self._lock:
            if value is None:
                self._misses += 1
            else:
                self._hits += 1
        return json.loads(value) if value is not None else None

    def set(self, key: str, value: Any) -> None:
        if self.ttl_seconds == 0:
            return
        encoded = json.dumps(value, separators=(",", ":"), sort_keys=True)
        self._client.setex(self._key(key), self.ttl_seconds, encoded)

    def _invalidate_prefix(self, prefix: str) -> None:
        pattern = self._key(f"{prefix}*")
        keys = list(self._client.scan_iter(match=pattern, count=500))
        if keys:
            self._client.delete(*keys)

    def invalidate_user(self, user_id: int) -> None:
        self._invalidate_prefix(f"user:{int(user_id)}:")

    def invalidate_session(self, session_id: str) -> None:
        self._invalidate_prefix(f"session:{session_id}:")

    def stats(self) -> dict[str, int | float | str]:
        with self._lock:
            total = self._hits + self._misses
            value: dict[str, int | float | str] = {
                "backend": "redis",
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total else 0.0,
                "entries": -1,
            }
        CACHE_ENTRIES.set(0)
        CACHE_HIT_RATE.set(float(value["hit_rate"]))
        return value


class FixedWindowRateLimiter:
    """Process-local fixed-window limiter; use a gateway for distributed limits."""

    def __init__(self, limit: int, window_seconds: int = 60) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._windows: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            start, count = self._windows.get(key, (now, 0))
            if now - start >= self.window_seconds:
                start, count = now, 0
            if count >= self.limit:
                self._windows[key] = (start, count)
                return False
            self._windows[key] = (start, count + 1)
            if len(self._windows) > 10_000:
                self._windows = {
                    token: value
                    for token, value in self._windows.items()
                    if now - value[0] < self.window_seconds
                }
            RATE_LIMIT_KEYS.set(len(self._windows))
            return True


class RedisFixedWindowRateLimiter:
    """Atomic Redis-backed fixed-window limiter for horizontally scaled APIs."""

    def __init__(
        self,
        limit: int,
        window_seconds: int = 60,
        key_prefix: str = "smartrec",
        url: str = "redis://localhost:6379/0",
        client: Any | None = None,
    ) -> None:
        if limit < 1 or window_seconds < 1:
            raise ValueError("limit and window_seconds must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix.strip()
        self._client = client or RedisTTLCache._build_client(url)

    def allow(self, key: str) -> bool:
        import hashlib

        bucket = int(time.time() // self.window_seconds)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        redis_key = f"{self.key_prefix}:rate:{bucket}:{digest}"
        count = int(self._client.incr(redis_key))
        if count == 1:
            self._client.expire(redis_key, self.window_seconds + 1)
        return count <= self.limit
