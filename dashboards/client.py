"""Clients used by the Streamlit dashboard.

The hosted dashboard can run without a separately deployed FastAPI service by
using the small, tracked MovieLens sample as a deterministic demo backend.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import requests


class DashboardApiError(RuntimeError):
    """Raised when the live API cannot satisfy a dashboard request."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class SmartRecApiClient:
    """API client with bounded timeouts and useful error messages."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        timeout: float = 3.0,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.api_key = api_key.strip() if api_key else None
        self.session = requests.Session()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        try:
            headers = {"X-API-Key": self.api_key} if self.api_key else None
            response = self.session.request(
                method,
                f"{self.base_url}{path}",
                params=params,
                json=json,
                headers=headers,
                timeout=self.timeout,
            )
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise DashboardApiError(f"API unavailable: {exc}") from exc
        if not response.ok:
            detail = payload.get("detail", payload.get("error", response.text))
            raise DashboardApiError(
                f"API returned {response.status_code}: {detail}",
                status_code=response.status_code,
            )
        if not isinstance(payload, dict):
            raise DashboardApiError("API response was not a JSON object")
        return payload

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def ready(self) -> dict[str, Any]:
        return self._request("GET", "/ready")

    def models(self) -> dict[str, Any]:
        return self._request("GET", "/models")

    def stream_status(self) -> dict[str, Any]:
        return self._request("GET", "/stream/status")

    def metrics_summary(self) -> dict[str, Any]:
        return self._request("GET", "/metrics/summary")

    def monitoring_snapshot(self) -> dict[str, Any]:
        return self._request("GET", "/monitoring/snapshot")

    def monitoring_drift(self) -> dict[str, Any]:
        return self._request("GET", "/monitoring/drift")

    def recommendations(
        self,
        user_id: int,
        k: int = 10,
        *,
        session_id: str | None = None,
        category: str | None = None,
        device: str | None = None,
        hour: int | None = None,
        diversity_lambda: float | None = None,
        exclude_item_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"k": k}
        for key, value in {
            "session_id": session_id,
            "category": category,
            "device": device,
            "hour": hour,
            "diversity_lambda": diversity_lambda,
        }.items():
            if value is not None and value != "":
                params[key] = value
        if exclude_item_ids:
            params["exclude_item_ids"] = [int(item_id) for item_id in exclude_item_ids]
        return self._request("GET", f"/recommendations/{int(user_id)}", params=params)

    def session_recommendations(
        self, session_id: str, k: int = 10, diversity_lambda: float | None = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"k": k}
        if diversity_lambda is not None:
            params["diversity_lambda"] = diversity_lambda
        return self._request("GET", f"/recommendations/session/{session_id}", params=params)

    def similar_items(self, item_id: int, k: int = 5) -> dict[str, Any]:
        return self._request("GET", f"/similar-items/{int(item_id)}", params={"k": k})

    def explanation(self, user_id: int, item_id: int) -> dict[str, Any]:
        return self._request("GET", f"/explanations/{int(user_id)}/{int(item_id)}")

    def trending(self, k: int = 10, category: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"k": k}
        if category:
            params["category"] = category
        return self._request("GET", "/trending", params=params)

    def create_user(
        self,
        user_id: int | None = None,
        preferred_genres: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"preferred_genres": preferred_genres or []}
        if user_id is not None:
            payload["user_id"] = user_id
        return self._request("POST", "/users", json=payload)

    def ensure_user(self, user_id: int) -> dict[str, Any]:
        """Make a dashboard demo profile available for feedback actions.

        Recommendation retrieval intentionally supports anonymous/cold users,
        while explicit feedback requires a registered profile. A 409 means
        the profile already exists and is therefore a successful outcome.
        """

        try:
            return self.create_user(user_id=int(user_id))
        except DashboardApiError as exc:
            if exc.status_code == 409:
                return {"user_id": int(user_id), "existing": True}
            raise

    def feedback(
        self,
        user_id: int,
        item_id: int,
        feedback_type: str,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/feedback",
            json={
                "user_id": int(user_id),
                "item_id": int(item_id),
                "feedback_type": feedback_type,
                "session_id": session_id,
            },
        )


class LocalDemoApiClient:
    """Deterministic fallback for a hosted dashboard without a public API URL.

    This is intentionally a small demo service, not a replacement for the
    production API. It keeps the public Streamlit app useful when the API is
    running only on a developer machine.
    """

    base_url = "local-demo://movielens"
    is_local_demo = True

    def __init__(self) -> None:
        sample_dir = Path(__file__).resolve().parents[1] / "data" / "sample" / "movielens-25m"
        movies = pd.read_csv(sample_dir / "movies.csv")
        ratings = pd.read_csv(
            sample_dir / "ratings.csv",
            usecols=["userId", "movieId", "rating", "timestamp"],
        )
        rating_stats = (
            ratings.groupby("movieId")
            .agg(rating=("rating", "mean"), rating_count=("rating", "count"))
            .reset_index()
        )
        self.catalog = movies.merge(rating_stats, on="movieId", how="left").fillna(
            {"rating": 0.0, "rating_count": 0}
        )
        self.catalog["score"] = self.catalog.apply(
            lambda row: float(row["rating"]) + 0.25 * math.log1p(float(row["rating_count"])),
            axis=1,
        )
        self.catalog = self.catalog.sort_values(
            ["score", "rating_count", "movieId"], ascending=[False, False, True]
        ).reset_index(drop=True)
        self.user_history = (
            ratings.sort_values("timestamp")
            .groupby("userId")["movieId"]
            .apply(lambda values: [int(value) for value in values.tolist()])
            .to_dict()
        )
        self.created_users: set[int] = set()
        self.feedback_events: list[dict[str, Any]] = []

    def _genres(self, value: Any) -> list[str]:
        return [
            genre
            for genre in str(value or "").split("|")
            if genre and genre != "(no genres listed)"
        ]

    def _explanation(self, history: list[int]) -> dict[str, Any]:
        recent_history = history[-10:]
        return {
            "supporting_evidence": {
                "base_explanation": {
                    "model": "local_demo_popularity",
                    "recent_sequence": recent_history[-5:],
                    "transition_count": 0,
                },
                "user_history_item_ids": recent_history,
                "rerank_contributions": {
                    "relevance": 0.72,
                    "novelty": 0.12,
                    "long_tail": 0.08,
                    "serendipity": 0.08,
                    "redundancy": 0.0,
                },
            }
        }

    def _item(
        self,
        row: pd.Series,
        rank: int,
        history: list[int] | None = None,
        score: float | None = None,
    ) -> dict[str, Any]:
        return {
            "item_id": int(row["movieId"]),
            "title": str(row["title"]),
            "genres": self._genres(row["genres"]),
            "score": float(score if score is not None else row["score"]),
            "rank": rank,
            "model_version": "local-demo-popularity-v1",
            "explanation": self._explanation(history or []),
        }

    def _pool(self, category: str | None = None) -> pd.DataFrame:
        pool = self.catalog
        if category:
            category_key = str(category).lower().replace("'", "")
            matches = pool["genres"].astype(str).str.lower().str.replace("'", "", regex=False)
            pool = pool[matches.str.contains(category_key, regex=False)]
        return pool

    def _recommend_from_pool(
        self,
        pool: pd.DataFrame,
        user_id: int,
        k: int,
        *,
        session_id: str | None = None,
        exclude_item_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        history = self.user_history.get(int(user_id), [])
        excluded = {int(item_id) for item_id in (exclude_item_ids or [])}
        excluded.update(history)
        candidates = pool[~pool["movieId"].isin(excluded)]
        if candidates.empty:
            candidates = pool[~pool["movieId"].isin(set(exclude_item_ids or []))]
        if candidates.empty:
            candidates = pool
        if candidates.empty:
            return []

        # Rotate a stable position per profile/session so the demo does not
        # show exactly the same list for every visitor.
        offset = (int(user_id) * 7 + len(session_id or "")) % len(candidates)
        rotated = pd.concat([candidates.iloc[offset:], candidates.iloc[:offset]])
        selected = rotated.head(max(1, int(k)))
        return [
            self._item(row, rank, history)
            for rank, (_, row) in enumerate(selected.iterrows(), start=1)
        ]

    def health(self) -> dict[str, Any]:
        return {"service": "SmartRec AI demo", "version": "local-demo-v1", "status": "ok"}

    def ready(self) -> dict[str, Any]:
        return {
            "status": "ready",
            "model_name": "local_demo_popularity",
            "model_version": "local-demo-popularity-v1",
        }

    def models(self) -> dict[str, Any]:
        return {
            "available": True,
            "models": [{"name": "local_demo_popularity", "version": "local-demo-popularity-v1"}],
        }

    def stream_status(self) -> dict[str, Any]:
        return {"published": 0, "processed": 0, "pending": 0, "dead_lettered": 0, "errors": 0}

    def metrics_summary(self) -> dict[str, Any]:
        return {
            "users": len(self.user_history),
            "interactions": int(self.catalog["rating_count"].sum()),
            "cache_hit_rate": 0.0,
            "model_version": "local-demo-popularity-v1",
        }

    def monitoring_snapshot(self) -> dict[str, Any]:
        return {
            "snapshot": {
                "catalogue_coverage": 0.0,
                "top_10_exposure_share": 0.0,
                "latency_p95_ms": 1.0,
                "error_rate": 0.0,
                "status": "demo",
                "recommendation_requests": 0,
                "alerts": [],
            }
        }

    def monitoring_drift(self) -> dict[str, Any]:
        return {"report": {"status": "insufficient_data", "alerts": []}}

    def recommendations(
        self,
        user_id: int,
        k: int = 10,
        *,
        session_id: str | None = None,
        category: str | None = None,
        device: str | None = None,
        hour: int | None = None,
        diversity_lambda: float | None = None,
        exclude_item_ids: list[int] | None = None,
    ) -> dict[str, Any]:
        recommendations = self._recommend_from_pool(
            self._pool(category),
            user_id,
            k,
            session_id=session_id,
            exclude_item_ids=exclude_item_ids,
        )
        return {"recommendations": recommendations, "model_version": "local-demo-popularity-v1"}

    def session_recommendations(
        self, session_id: str, k: int = 10, diversity_lambda: float | None = None
    ) -> dict[str, Any]:
        return self.recommendations(1, k, session_id=session_id)

    def similar_items(self, item_id: int, k: int = 5) -> dict[str, Any]:
        matches = self.catalog[self.catalog["movieId"] == int(item_id)]
        if matches.empty:
            return {"recommendations": []}
        target_genres = set(self._genres(matches.iloc[0]["genres"]))
        candidates = self.catalog[self.catalog["movieId"] != int(item_id)].copy()
        candidates["overlap"] = candidates["genres"].map(
            lambda value: len(target_genres.intersection(self._genres(value)))
        )
        candidates = candidates[candidates["overlap"] > 0].sort_values(
            ["overlap", "score"], ascending=[False, False]
        )
        return {
            "recommendations": [
                self._item(row, rank, score=float(row["score"]) + float(row["overlap"]))
                for rank, (_, row) in enumerate(candidates.head(k).iterrows(), start=1)
            ]
        }

    def explanation(self, user_id: int, item_id: int) -> dict[str, Any]:
        history = self.user_history.get(int(user_id), [])
        return self._explanation(history) | {"user_id": int(user_id), "item_id": int(item_id)}

    def trending(self, k: int = 10, category: str | None = None) -> dict[str, Any]:
        return {
            "recommendations": self._recommend_from_pool(self._pool(category), 0, k),
            "model_version": "local-demo-popularity-v1",
        }

    def create_user(
        self,
        user_id: int | None = None,
        preferred_genres: list[str] | None = None,
    ) -> dict[str, Any]:
        new_user_id = int(user_id) if user_id is not None else 900000 + len(self.created_users) + 1
        self.created_users.add(new_user_id)
        self.user_history.setdefault(new_user_id, [])
        return {"user_id": new_user_id, "preferred_genres": preferred_genres or [], "demo": True}

    def ensure_user(self, user_id: int) -> dict[str, Any]:
        return self.create_user(user_id=int(user_id))

    def feedback(
        self,
        user_id: int,
        item_id: int,
        feedback_type: str,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        self.feedback_events.append(
            {
                "user_id": int(user_id),
                "item_id": int(item_id),
                "feedback_type": feedback_type,
                "session_id": session_id,
            }
        )
        return {"accepted": True, "demo": True}
