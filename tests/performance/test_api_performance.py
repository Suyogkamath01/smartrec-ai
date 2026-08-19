"""Low-cost performance sanity checks for the local API contract."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app


def test_recommendation_endpoint_returns_valid_results_within_sanity_budget() -> None:
    client = TestClient(create_app(Path(__file__).parents[2] / "configs" / "demo.yaml"))
    latencies: list[float] = []
    for index in range(10):
        started = time.perf_counter()
        response = client.get(f"/recommendations/1?k=5&session_id=performance-{index}")
        latencies.append((time.perf_counter() - started) * 1_000.0)
        assert response.status_code == 200
        assert response.json()["recommendations"]
    assert max(latencies) < 2_000.0
