"""Leakage-aware candidate ranking features."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from smartrec_ai.recommenders.content import ContentBasedRecommender


class RankingFeatureBuilder:
    """Build deterministic user-item-context features for candidate ranking.

    All aggregate statistics are fitted on the interaction frame supplied to
    ``fit``. This keeps validation and test labels out of feature construction.
    """

    feature_names = (
        "retrieval_score",
        "retrieval_rank",
        "semantic_score",
        "log_item_popularity",
        "item_mean_rating",
        "item_recency_days",
        "log_user_activity",
        "user_mean_rating",
        "genre_affinity",
        "context_genre_match",
        "category_candidate_frequency",
        "category_novelty",
        "long_tail_prior",
        "metadata_completeness",
        "context_hour_sin",
        "context_hour_cos",
        "context_weekday_sin",
        "context_weekday_cos",
        "session_length",
    )

    def __init__(self, content_model: ContentBasedRecommender | None = None) -> None:
        self.content_model = content_model
        self.item_counts: dict[int, int] = {}
        self.item_mean_ratings: dict[int, float] = {}
        self.item_latest_timestamp: dict[int, float] = {}
        self.user_counts: dict[int, int] = {}
        self.user_mean_ratings: dict[int, float] = {}
        self.user_history: dict[int, set[int]] = {}
        self.item_genres: dict[int, set[str]] = {}
        self.latest_timestamp = 0.0
        self.long_tail_cutoff = 1
        self.is_fitted = False

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        """Fit aggregates and optional semantic content model on training data."""

        required = {"userId", "movieId"}
        if required - set(interactions.columns):
            raise ValueError(f"Ranking features require columns: {sorted(required)}")
        self.item_counts = {
            int(item_id): int(count)
            for item_id, count in interactions.groupby("movieId").size().items()
        }
        self.user_counts = {
            int(user_id): int(count)
            for user_id, count in interactions.groupby("userId").size().items()
        }
        self.user_history = {
            int(user_id): {int(item_id) for item_id in values}
            for user_id, values in interactions.groupby("userId")["movieId"]
        }
        if "rating" in interactions:
            self.item_mean_ratings = {
                int(item_id): float(value)
                for item_id, value in interactions.groupby("movieId")["rating"].mean().items()
            }
            self.user_mean_ratings = {
                int(user_id): float(value)
                for user_id, value in interactions.groupby("userId")["rating"].mean().items()
            }
        if "timestamp" in interactions:
            self.latest_timestamp = float(interactions["timestamp"].max())
            self.item_latest_timestamp = {
                int(item_id): float(value)
                for item_id, value in interactions.groupby("movieId")["timestamp"].max().items()
            }
        counts = np.asarray(list(self.item_counts.values()), dtype=float)
        self.long_tail_cutoff = max(1, int(np.percentile(counts, 25))) if len(counts) else 1
        if items is not None and "movieId" in items:
            genres = items.copy()
            if "genres" not in genres:
                genres["genres"] = ""
            self.item_genres = {
                int(row.movieId): {
                    genre.lower()
                    for genre in str(row.genres).split("|")
                    if genre and genre != "(no genres listed)"
                }
                for row in genres[["movieId", "genres"]].itertuples(index=False)
            }
        if self.content_model is not None:
            self.content_model.fit(interactions, items)
        self.is_fitted = True
        return self

    def transform(
        self,
        user_id: int,
        candidate_ids: list[int],
        retrieval_scores: Mapping[int, float],
        context: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Transform a retrieved candidate list into a feature matrix."""

        if not self.is_fitted:
            raise RuntimeError("RankingFeatureBuilder must be fitted before transform")
        context = context or {}
        semantic_scores = (
            self.content_model.score(user_id, candidate_ids, context)
            if self.content_model is not None
            else {}
        )
        user_history = self.user_history.get(int(user_id), set())
        user_genres = set().union(
            *(self.item_genres.get(item_id, set()) for item_id in user_history)
        )
        current_genres = {str(value).lower() for value in context.get("current_genres", [])}
        candidate_genre_frequency: dict[str, int] = {}
        for item_id in candidate_ids:
            for genre in self.item_genres.get(int(item_id), set()):
                candidate_genre_frequency[genre] = candidate_genre_frequency.get(genre, 0) + 1
        hour = float(context.get("hour", 0.0))
        weekday = float(context.get("day_of_week", 0.0))
        rows: list[dict[str, float]] = []
        for rank, item_id in enumerate(candidate_ids, start=1):
            item_genres = self.item_genres.get(int(item_id), set())
            matching_genres = item_genres & user_genres
            context_matching_genres = item_genres & current_genres
            frequency = (
                float(np.mean([candidate_genre_frequency[genre] for genre in item_genres]))
                if item_genres
                else 1.0
            )
            item_latest = self.item_latest_timestamp.get(int(item_id), self.latest_timestamp)
            item_age_days = max(0.0, self.latest_timestamp - item_latest) / 86_400.0
            rows.append(
                {
                    "retrieval_score": float(retrieval_scores.get(int(item_id), 0.0)),
                    "retrieval_rank": float(rank),
                    "semantic_score": float(semantic_scores.get(int(item_id), 0.0)),
                    "log_item_popularity": float(np.log1p(self.item_counts.get(int(item_id), 0))),
                    "item_mean_rating": self.item_mean_ratings.get(int(item_id), 0.0),
                    "item_recency_days": item_age_days,
                    "log_user_activity": float(np.log1p(self.user_counts.get(int(user_id), 0))),
                    "user_mean_rating": self.user_mean_ratings.get(int(user_id), 0.0),
                    "genre_affinity": len(matching_genres) / max(len(item_genres), 1),
                    "context_genre_match": len(context_matching_genres) / max(len(item_genres), 1),
                    "category_candidate_frequency": frequency,
                    "category_novelty": 1.0 / frequency,
                    "long_tail_prior": float(
                        self.item_counts.get(int(item_id), 0) <= self.long_tail_cutoff
                    ),
                    "metadata_completeness": float(bool(item_genres)),
                    "context_hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
                    "context_hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
                    "context_weekday_sin": float(np.sin(2.0 * np.pi * weekday / 7.0)),
                    "context_weekday_cos": float(np.cos(2.0 * np.pi * weekday / 7.0)),
                    "session_length": float(context.get("session_length", 0.0)),
                }
            )
        return pd.DataFrame(rows, columns=self.feature_names, dtype=np.float32)
