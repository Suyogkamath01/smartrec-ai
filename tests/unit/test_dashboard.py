"""Tests for dashboard report provenance and API-client request shaping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from dashboards.client import DashboardApiError, SmartRecApiClient
from dashboards.data import DashboardData
from dashboards.streamlit_app import _specific_reason


class _Response:
    ok = True
    status_code = 200
    text = "ok"

    def json(self) -> dict[str, Any]:
        return {"recommendations": [], "status": "ok"}


class _Session:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> _Response:
        self.calls.append({"method": method, "url": url, **kwargs})
        return _Response()


def test_dashboard_data_uses_executed_artifacts() -> None:
    data = DashboardData(Path(__file__).parents[2])
    comparison = data.model_comparison()
    tradeoff = data.diversity_tradeoff()
    summary = data.dataset_summary()

    assert comparison is not None
    assert "model_name" in comparison.frame
    assert "user_user_cf" in set(comparison.frame["model_name"])
    assert tradeoff is not None
    assert "mmr_lambda_sensitivity" in tradeoff
    assert summary["quality"]["status"] == "passed"
    assert comparison.source.name == "combined_model_comparison.csv"


def test_dashboard_reason_uses_item_and_serving_signals() -> None:
    recommendation = {
        "rank": 2,
        "title": "Example Film",
        "genres": ["drama", "thriller"],
    }
    explanation = {
        "supporting_evidence": {
            "user_history_item_ids": [],
            "rerank_contributions": {"serendipity": 0.4, "redundancy": 0.1},
        }
    }

    reason = _specific_reason(recommendation, explanation)

    assert "Example Film" not in reason
    assert "Drama · Thriller" in reason
    assert "rank-2" in reason
    assert "Recommended from recency-weighted catalogue popularity" not in reason


def test_dashboard_client_preserves_context_and_diversity_controls() -> None:
    client = SmartRecApiClient("http://api.test")
    session = _Session()
    client.session = session

    client.recommendations(
        7,
        5,
        session_id="s-1",
        category="Drama",
        device="ios",
        hour=18,
        diversity_lambda=0.75,
        exclude_item_ids=[11, 12],
    )

    assert len(session.calls) == 1
    call = session.calls[0]
    assert call["method"] == "GET"
    assert call["url"] == "http://api.test/recommendations/7"
    assert call["params"]["session_id"] == "s-1"
    assert call["params"]["category"] == "Drama"
    assert call["params"]["diversity_lambda"] == 0.75
    assert call["params"]["exclude_item_ids"] == [11, 12]


def test_dashboard_client_ensures_feedback_profile() -> None:
    client = SmartRecApiClient("http://api.test")
    session = _Session()
    client.session = session

    result = client.ensure_user(42)

    assert result["status"] == "ok"
    assert session.calls[0]["method"] == "POST"
    assert session.calls[0]["url"] == "http://api.test/users"
    assert session.calls[0]["json"]["user_id"] == 42


def test_dashboard_client_exposes_phase13_monitoring_surfaces() -> None:
    client = SmartRecApiClient("http://api.test")
    session = _Session()
    client.session = session

    client.monitoring_snapshot()
    client.monitoring_drift()

    assert [call["url"] for call in session.calls] == [
        "http://api.test/monitoring/snapshot",
        "http://api.test/monitoring/drift",
    ]


def test_dashboard_client_surfaces_http_failures() -> None:
    class FailedResponse(_Response):
        ok = False
        status_code = 503
        text = "unavailable"

        def json(self) -> dict[str, Any]:
            return {"detail": "model unavailable"}

    class FailedSession(_Session):
        def request(self, method: str, url: str, **kwargs: Any) -> FailedResponse:
            return FailedResponse()

    client = SmartRecApiClient()
    client.session = FailedSession()
    with pytest.raises(DashboardApiError, match="503"):
        client.ready()
