"""Windowed recommendation and online-service health measurements."""

from __future__ import annotations

from collections import Counter, deque
from datetime import UTC, datetime
from typing import Any

import numpy as np


def _gini(values: list[float]) -> float:
    if not values or sum(values) <= 0:
        return 0.0
    ordered = np.sort(np.asarray(values, dtype=float))
    index = np.arange(1, len(ordered) + 1)
    return float(
        2 * np.sum(index * ordered) / (len(ordered) * np.sum(ordered))
        - (len(ordered) + 1) / len(ordered)
    )


class RecommendationHealthMonitor:
    """Bounded-memory monitor for exposure concentration, latency, and event flow."""

    def __init__(
        self,
        *,
        catalogue_size: int = 0,
        low_coverage_threshold: float = 0.05,
        high_popularity_concentration_threshold: float = 0.5,
        high_latency_p95_ms: float = 500.0,
        error_rate_threshold: float = 0.05,
        minimum_window_events: int = 30,
        window_size: int = 2_000,
    ) -> None:
        self.catalogue_size = max(int(catalogue_size), 0)
        self.low_coverage_threshold = float(low_coverage_threshold)
        self.high_popularity_concentration_threshold = float(
            high_popularity_concentration_threshold
        )
        self.high_latency_p95_ms = float(high_latency_p95_ms)
        self.error_rate_threshold = float(error_rate_threshold)
        self.minimum_window_events = int(minimum_window_events)
        self.recommendations: deque[tuple[int, ...]] = deque(maxlen=window_size)
        self.invalid_counts: deque[int] = deque(maxlen=window_size)
        self.latencies_ms: deque[float] = deque(maxlen=window_size)
        self.request_outcomes: deque[bool] = deque(maxlen=window_size)
        self.event_times: deque[float] = deque(maxlen=window_size)
        self.event_types: Counter[str] = Counter()
        self.schema_failures = 0
        self.stream_errors = 0
        self.dead_letters = 0

    def record_recommendations(
        self,
        item_ids: list[int],
        *,
        latency_ms: float | None = None,
        valid_item_ids: set[int] | None = None,
    ) -> None:
        values = tuple(int(item_id) for item_id in item_ids)
        self.recommendations.append(values)
        invalid_count = 0
        if valid_item_ids is not None:
            invalid_count = sum(item_id not in valid_item_ids for item_id in values)
        self.invalid_counts.append(invalid_count)
        if latency_ms is not None:
            self.latencies_ms.append(max(float(latency_ms), 0.0))

    def record_request(self, status_code: int, latency_ms: float) -> None:
        self.request_outcomes.append(200 <= int(status_code) < 400)
        self.latencies_ms.append(max(float(latency_ms), 0.0))

    def record_event(
        self,
        event_type: str,
        timestamp: datetime | None = None,
        *,
        schema_valid: bool = True,
    ) -> None:
        value = timestamp or datetime.now(UTC)
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        self.event_times.append(value.timestamp())
        self.event_types[str(event_type)] += 1
        if not schema_valid:
            self.schema_failures += 1

    def record_stream_error(self, *, dead_letter: bool = False) -> None:
        self.stream_errors += 1
        if dead_letter:
            self.dead_letters += 1

    def set_catalogue_size(self, value: int) -> None:
        self.catalogue_size = max(int(value), 0)

    def snapshot(self) -> dict[str, Any]:
        recommendations = [item_id for values in self.recommendations for item_id in values]
        counts = Counter(recommendations)
        invalid_recommendations = sum(self.invalid_counts)
        coverage = len(counts) / self.catalogue_size if self.catalogue_size else None
        top10_share = (
            sum(value for _, value in counts.most_common(10)) / len(recommendations)
            if recommendations
            else 0.0
        )
        latencies = np.asarray(list(self.latencies_ms), dtype=float)
        p50 = float(np.percentile(latencies, 50)) if len(latencies) else None
        p95 = float(np.percentile(latencies, 95)) if len(latencies) else None
        error_rate = (
            1.0 - float(np.mean(list(self.request_outcomes))) if self.request_outcomes else 0.0
        )
        event_rate = 0.0
        if len(self.event_times) >= 2:
            span = max(self.event_times[-1] - self.event_times[0], 1.0)
            event_rate = len(self.event_times) / span * 60.0
        alerts: list[dict[str, Any]] = []
        enough_recommendations = len(self.recommendations) >= self.minimum_window_events
        if (
            enough_recommendations
            and coverage is not None
            and coverage < self.low_coverage_threshold
        ):
            alerts.append(
                {
                    "code": "low_catalogue_coverage",
                    "severity": "warning",
                    "value": coverage,
                    "threshold": self.low_coverage_threshold,
                    "message": "Recommendation exposure covers too little of the catalogue.",
                }
            )
        if enough_recommendations and top10_share > self.high_popularity_concentration_threshold:
            alerts.append(
                {
                    "code": "high_popularity_concentration",
                    "severity": "warning",
                    "value": top10_share,
                    "threshold": self.high_popularity_concentration_threshold,
                    "message": "The top ten items receive excessive recommendation exposure.",
                }
            )
        if p95 is not None and p95 > self.high_latency_p95_ms:
            alerts.append(
                {
                    "code": "high_p95_latency",
                    "severity": "warning",
                    "value": p95,
                    "threshold": self.high_latency_p95_ms,
                    "message": "Observed request/recommendation latency exceeds the SLO budget.",
                }
            )
        if error_rate > self.error_rate_threshold:
            alerts.append(
                {
                    "code": "elevated_error_rate",
                    "severity": "critical",
                    "value": error_rate,
                    "threshold": self.error_rate_threshold,
                    "message": "The HTTP error rate exceeds the configured warning threshold.",
                }
            )
        if self.schema_failures:
            alerts.append(
                {
                    "code": "schema_failures",
                    "severity": "critical",
                    "value": self.schema_failures,
                    "message": "Malformed events have been observed and require investigation.",
                }
            )
        status = (
            "critical"
            if any(item["severity"] == "critical" for item in alerts)
            else ("warning" if alerts else "healthy")
        )
        return {
            "status": status,
            "recommendation_requests": len(self.recommendations),
            "recommendation_slots": len(recommendations),
            "catalogue_size": self.catalogue_size,
            "catalogue_coverage": coverage,
            "top_10_exposure_share": float(top10_share),
            "exposure_gini": _gini([float(value) for value in counts.values()]),
            "invalid_recommendation_rate": (invalid_recommendations / max(len(recommendations), 1)),
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
            "error_rate": error_rate,
            "event_throughput_per_minute": event_rate,
            "event_type_counts": dict(self.event_types),
            "stream_errors": self.stream_errors,
            "dead_letters": self.dead_letters,
            "schema_failures": self.schema_failures,
            "alerts": alerts,
        }
