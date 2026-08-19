"""Application-facing bridge for runtime health and online feature drift."""

from __future__ import annotations

from collections import Counter, deque
from typing import Any

import pandas as pd

from smartrec_ai.config import AppConfig
from smartrec_ai.monitoring.drift import DriftDetector
from smartrec_ai.monitoring.health import RecommendationHealthMonitor
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.streaming.events import InteractionEvent


class RuntimeMonitoringService:
    """Keep bounded online observations and compare them with a reproducible baseline."""

    def __init__(self, config: AppConfig, paths: ProjectPaths, catalogue_size: int = 0) -> None:
        self.config = config
        self.paths = paths
        settings = config.monitoring
        self.health = RecommendationHealthMonitor(
            catalogue_size=catalogue_size,
            low_coverage_threshold=settings.low_coverage_threshold,
            high_popularity_concentration_threshold=settings.high_popularity_concentration_threshold,
            high_latency_p95_ms=settings.high_latency_p95_ms,
            error_rate_threshold=settings.error_rate_threshold,
            minimum_window_events=settings.minimum_window_events,
            window_size=settings.monitor_window_size,
        )
        self.detector = DriftDetector(
            psi_threshold=settings.drift_psi_threshold,
            ks_pvalue_threshold=settings.drift_ks_pvalue_threshold,
            minimum_rows=settings.minimum_window_events,
        )
        self._user_counts: Counter[int] = Counter()
        self._item_counts: Counter[int] = Counter()
        self._activity_window: deque[tuple[int, int]] = deque(maxlen=settings.monitor_window_size)
        self._current_rows: deque[dict[str, Any]] = deque(maxlen=settings.monitor_window_size)
        self.reference = self._load_reference(paths, config)

    @staticmethod
    def _load_reference(paths: ProjectPaths, config: AppConfig) -> pd.DataFrame:
        path = paths.sample / config.dataset.name / "ratings.csv"
        if not path.exists():
            return pd.DataFrame()
        frame = pd.read_csv(path, nrows=config.monitoring.reference_sample_rows)
        if frame.empty:
            return frame
        user_activity = frame.groupby("userId")["movieId"].transform("size")
        item_activity = frame.groupby("movieId")["userId"].transform("size")
        timestamp = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
        return pd.DataFrame(
            {
                "event_type": "rating",
                "rating": frame["rating"],
                "watch_time_seconds": float("nan"),
                "hour": timestamp.dt.hour,
                "day_of_week": timestamp.dt.dayofweek,
                "user_activity": user_activity,
                "item_activity": item_activity,
            }
        )

    def set_catalogue_size(self, value: int) -> None:
        self.health.set_catalogue_size(value)

    def record_api_request(self, status_code: int, latency_ms: float) -> None:
        if self.config.monitoring.enabled:
            self.health.record_request(status_code, latency_ms)

    def record_recommendations(
        self,
        item_ids: list[int],
        *,
        latency_ms: float | None = None,
        valid_item_ids: set[int] | None = None,
    ) -> None:
        if self.config.monitoring.enabled:
            self.health.record_recommendations(
                item_ids, latency_ms=latency_ms, valid_item_ids=valid_item_ids
            )

    def record_event(self, event: InteractionEvent) -> None:
        if not self.config.monitoring.enabled:
            return
        self._user_counts[event.user_id] += 1
        self._item_counts[event.item_id] += 1
        if len(self._activity_window) == self._activity_window.maxlen:
            old_user_id, old_item_id = self._activity_window.popleft()
            self._user_counts[old_user_id] -= 1
            self._item_counts[old_item_id] -= 1
            if self._user_counts[old_user_id] <= 0:
                del self._user_counts[old_user_id]
            if self._item_counts[old_item_id] <= 0:
                del self._item_counts[old_item_id]
        self._activity_window.append((event.user_id, event.item_id))
        timestamp = event.timestamp
        self._current_rows.append(
            {
                "event_type": event.event_type,
                "rating": event.rating,
                "watch_time_seconds": event.watch_time_seconds,
                "hour": timestamp.hour,
                "day_of_week": timestamp.weekday(),
                "user_activity": self._user_counts[event.user_id],
                "item_activity": self._item_counts[event.item_id],
            }
        )
        self.health.record_event(event.event_type, timestamp)

    def record_stream_error(self, *, dead_letter: bool = False) -> None:
        if self.config.monitoring.enabled:
            self.health.record_stream_error(dead_letter=dead_letter)

    def snapshot(self) -> dict[str, Any]:
        value = self.health.snapshot()
        value["drift_status"] = self.drift_snapshot().get("status", "unavailable")
        value["current_feature_rows"] = len(self._current_rows)
        return value

    def drift_snapshot(self) -> dict[str, Any]:
        if self.reference.empty:
            return {"status": "unavailable", "reason": "reference dataset is not available"}
        current = pd.DataFrame(list(self._current_rows))
        if current.empty:
            return {
                "status": "insufficient_data",
                "reason": "no online feature observations have been recorded",
                "reference_rows": len(self.reference),
                "current_rows": 0,
            }
        report = self.detector.compare(self.reference, current)
        report["reference_source"] = str(
            (self.paths.sample / self.config.dataset.name / "ratings.csv").relative_to(
                self.paths.root
            )
        )
        return report
