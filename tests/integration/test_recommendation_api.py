"""Contract and security tests for the online recommendation surface."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

CONFIG = Path(__file__).parents[2] / "configs" / "demo.yaml"


def _client() -> TestClient:
    return TestClient(create_app(CONFIG))


def test_recommendation_lifecycle_excludes_consumed_items_and_caches() -> None:
    client = _client()
    user_id = 700_001
    item_id = 990_001

    assert client.post("/users", json={"user_id": user_id}).status_code == 201
    assert (
        client.post(
            "/items",
            json={"item_id": item_id, "title": "A controlled test item", "genres": ["Drama"]},
        ).status_code
        == 201
    )
    assert (
        client.post(
            "/interactions",
            json={
                "user_id": user_id,
                "item_id": item_id,
                "event_type": "like",
                "session_id": "api-test",
            },
        ).status_code
        == 201
    )
    stream_status = client.get("/stream/status")
    stream_process = client.post("/stream/process?max_batches=1")

    first = client.get("/recommendations/700001?k=5&device=mobile&hour=18")
    second = client.get("/recommendations/700001?k=5&device=mobile&hour=18")

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.headers["x-request-id"]
    assert first.headers["x-model-version"]
    assert stream_status.status_code == 200
    assert stream_status.json()["processed"] >= 1
    assert stream_status.json()["pending"] == 0
    assert stream_status.json()["refresh_pending_users"] >= 1
    assert stream_process.status_code == 200
    assert first.json()["cache_hit"] is False
    assert second.json()["cache_hit"] is True
    recommendations = second.json()["recommendations"]
    assert recommendations
    assert item_id not in {row["item_id"] for row in recommendations}
    assert [row["rank"] for row in recommendations] == list(range(1, len(recommendations) + 1))
    assert all(row["explanation"]["primary_reason"] for row in recommendations)


def test_auto_allocated_user_is_cold_start_safe() -> None:
    client = _client()
    created = client.post("/users", json={"preferred_genres": ["sci-fi"]})
    assert created.status_code == 201
    user_id = created.json()["user_id"]

    response = client.get(f"/recommendations/{user_id}?k=3")
    assert response.status_code == 200
    assert response.json()["recommendations"]


def test_category_context_changes_the_served_catalogue() -> None:
    client = _client()

    action = client.get(
        "/recommendations/1",
        params={"k": 5, "category": "action", "session_id": "category-action"},
    )
    romance = client.get(
        "/recommendations/1",
        params={"k": 5, "category": "romance", "session_id": "category-romance"},
    )

    assert action.status_code == 200
    assert romance.status_code == 200
    action_items = action.json()["recommendations"]
    romance_items = romance.json()["recommendations"]
    assert action_items and romance_items
    assert all("action" in item["genres"] for item in action_items)
    assert all("romance" in item["genres"] for item in romance_items)
    assert {item["item_id"] for item in action_items} != {item["item_id"] for item in romance_items}


def test_explicit_exclusions_support_a_fresh_recommendation_mix() -> None:
    client = _client()
    first = client.get(
        "/recommendations/1",
        params={"k": 3, "session_id": "fresh-mix-first"},
    )
    first_ids = [item["item_id"] for item in first.json()["recommendations"]]
    second = client.get(
        "/recommendations/1",
        params={
            "k": 3,
            "session_id": "fresh-mix-second",
            "exclude_item_ids": first_ids,
        },
    )

    assert first.status_code == second.status_code == 200
    assert not set(first_ids) & {item["item_id"] for item in second.json()["recommendations"]}


def test_session_catalogue_explanation_feedback_and_observability_endpoints() -> None:
    client = _client()
    user_id = 700_002
    item_id = 990_002
    client.post("/users", json={"user_id": user_id, "preferred_genres": ["comedy"]})
    client.post(
        "/items",
        json={"item_id": item_id, "title": "Session item", "genres": ["comedy"]},
    )
    client.post(
        "/interactions",
        json={
            "user_id": user_id,
            "item_id": item_id,
            "event_type": "view",
            "session_id": "session-api",
        },
    )

    session = client.get("/recommendations/session/session-api?k=3&diversity_lambda=0.5")
    similar = client.get(f"/similar-items/{item_id}?k=3")
    explanation = client.get(f"/explanations/{user_id}/{item_id}")
    trending = client.get("/trending?k=3&category=comedy")
    feedback = client.post(
        "/feedback",
        json={"user_id": user_id, "item_id": item_id, "feedback_type": "not_interested"},
    )
    models = client.get("/models")
    summary = client.get("/metrics/summary")
    metrics = client.get("/metrics")
    monitoring = client.get("/monitoring/snapshot")
    drift = client.get("/monitoring/drift")

    assert session.status_code == 200 and session.json()["session_id"] == "session-api"
    assert similar.status_code == 200
    assert explanation.status_code == 200
    assert explanation.json()["explanation"]["supporting_evidence"]["item"]["item_id"] == item_id
    assert trending.status_code == 200
    assert feedback.status_code == 201
    assert models.status_code == 200 and models.json()["active_model"]["active"] is True
    assert summary.status_code == 200 and summary.json()["feedback_events"] == 1
    assert metrics.status_code == 200 and b"smartrec_http_requests_total" in metrics.content
    assert monitoring.status_code == 200
    assert "catalogue_coverage" in monitoring.json()["snapshot"]
    assert drift.status_code == 200
    assert drift.json()["report"]["status"] in {
        "unavailable",
        "insufficient_data",
        "no_drift",
        "drift_detected",
    }


def test_request_validation_and_request_size_guard() -> None:
    client = _client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"
    assert client.get("/health", headers={"host": "untrusted.example"}).status_code == 400

    invalid_k = client.get("/recommendations/1?k=101")
    invalid_payload = client.post(
        "/items",
        json={"item_id": -1, "title": "bad", "genres": []},
        headers={"X-Request-ID": "safe-client-id"},
    )
    oversized = client.post(
        "/items",
        content=b"{}",
        headers={"Content-Length": str(2_000_000), "Content-Type": "application/json"},
    )

    assert invalid_k.status_code == 422
    assert invalid_k.json()["error"] == "request_rejected"
    assert invalid_payload.status_code == 422
    assert invalid_payload.headers["x-request-id"] == "safe-client-id"
    assert oversized.status_code == 413
    assert oversized.json()["error"] == "request_too_large"
