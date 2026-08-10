"""Tests for statistical drift and bounded recommendation-health monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from smartrec_ai.monitoring import DriftDetector, RecommendationHealthMonitor


def test_drift_detector_reports_stable_identical_windows() -> None:
    reference = pd.DataFrame({"score": np.arange(50), "surface": ["home"] * 50})
    report = DriftDetector(minimum_rows=20).compare(reference, reference.copy())

    assert report["status"] == "no_drift"
    assert not report["alerts"]
    assert all(not feature["drift_detected"] for feature in report["features"])


def test_drift_detector_reports_numeric_and_categorical_shift() -> None:
    reference = pd.DataFrame({"score": np.arange(50), "surface": ["home"] * 50})
    current = pd.DataFrame({"score": np.arange(100, 150), "surface": ["search"] * 50})
    report = DriftDetector(minimum_rows=20).compare(reference, current)

    assert report["status"] == "drift_detected"
    assert {item["feature"] for item in report["alerts"]} >= {"score", "surface"}


def test_health_monitor_emits_concentration_and_latency_alerts() -> None:
    monitor = RecommendationHealthMonitor(
        catalogue_size=100,
        minimum_window_events=2,
        low_coverage_threshold=0.1,
        high_popularity_concentration_threshold=0.5,
        high_latency_p95_ms=20,
    )
    monitor.record_recommendations([1, 2, 3], latency_ms=100, valid_item_ids=set(range(1, 101)))
    monitor.record_recommendations([1, 2, 3], latency_ms=100, valid_item_ids=set(range(1, 101)))
    snapshot = monitor.snapshot()

    codes = {alert["code"] for alert in snapshot["alerts"]}
    assert snapshot["status"] == "warning"
    assert "low_catalogue_coverage" in codes
    assert "high_p95_latency" in codes
