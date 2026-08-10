"""Onboarding and metadata-driven cold-start recommendation strategies."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from smartrec_ai.recommenders.base import Recommendation
from smartrec_ai.recommenders.baselines import PopularityRecommender, TrendingRecommender
from smartrec_ai.recommenders.content import ContentBasedRecommender


@dataclass(slots=True)
class UserOnboardingProfile:
    """Minimal, non-sensitive profile created from explicit onboarding choices."""

    user_id: int
    preferred_genres: set[str] = field(default_factory=set)
    liked_item_ids: set[int] = field(default_factory=set)


class ColdStartRecommender:
    """New-user and new-item fallback using metadata, popularity, and exploration."""

    def __init__(
        self,
        content_model: ContentBasedRecommender,
        popularity_model: PopularityRecommender,
        trending_model: TrendingRecommender | None = None,
        exploration_weight: float = 0.20,
    ) -> None:
        self.content_model = content_model
        self.popularity_model = popularity_model
        self.trending_model = trending_model
        self.exploration_weight = exploration_weight
        self.profiles: dict[int, UserOnboardingProfile] = {}

    @property
    def item_ids(self) -> list[int]:
        return self.content_model.item_ids

    def register_user(
        self,
        user_id: int,
        preferred_genres: set[str] | None = None,
        liked_item_ids: set[int] | None = None,
    ) -> UserOnboardingProfile:
        """Create or update a profile from user-selected, non-sensitive signals."""

        profile = UserOnboardingProfile(
            user_id=int(user_id),
            preferred_genres={genre.lower() for genre in (preferred_genres or set())},
            liked_item_ids={int(item_id) for item_id in (liked_item_ids or set())},
        )
        self.profiles[profile.user_id] = profile
        return profile

    @staticmethod
    def _normalise(scores: dict[int, float]) -> dict[int, float]:
        if not scores:
            return {}
        values = np.asarray(list(scores.values()), dtype=float)
        minimum, maximum = float(values.min()), float(values.max())
        if maximum <= minimum:
            return {item_id: 0.5 for item_id in scores}
        return {
            item_id: (score - minimum) / (maximum - minimum) for item_id, score in scores.items()
        }

    def _semantic_scores(self, liked_item_ids: set[int]) -> dict[int, float]:
        valid_indices = [
            self.content_model.item_to_index[item_id]
            for item_id in liked_item_ids
            if item_id in self.content_model.item_to_index
        ]
        if not valid_indices:
            return {item_id: 0.0 for item_id in self.item_ids}
        matrix = self.content_model.encoder.matrix
        profile = matrix[valid_indices].mean(axis=0)
        scores = profile @ matrix.T
        if hasattr(scores, "toarray"):
            values = np.asarray(scores.toarray()).ravel()
        else:
            values = np.asarray(scores).ravel()
        return {item_id: float(score) for item_id, score in zip(self.item_ids, values, strict=True)}

    def _genre_scores(self, preferred_genres: set[str]) -> dict[int, float]:
        metadata = self.content_model.item_metadata
        if metadata is None:
            return {item_id: 0.0 for item_id in self.item_ids}
        preferred = {genre.lower() for genre in preferred_genres}
        scores: dict[int, float] = {}
        for row in metadata[["movieId", "genres"]].itertuples(index=False):
            genres = {genre.lower() for genre in str(row.genres).split("|")}
            scores[int(row.movieId)] = float(bool(preferred & genres)) if preferred else 0.0
        return scores

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Recommend for a registered onboarding profile, including exploration."""

        profile = self.profiles.get(int(user_id), UserOnboardingProfile(int(user_id)))
        semantic = self._normalise(self._semantic_scores(profile.liked_item_ids))
        genre = self._normalise(self._genre_scores(profile.preferred_genres))
        popularity = self._normalise(self.popularity_model.item_scores)
        trending = (
            self._normalise(self.trending_model.item_scores)
            if self.trending_model is not None
            else popularity
        )
        scores = {
            item_id: (
                0.50 * semantic.get(item_id, 0.0)
                + 0.25 * genre.get(item_id, 0.0)
                + 0.25 * popularity.get(item_id, 0.0)
            )
            for item_id in self.item_ids
        }
        if self.exploration_weight:
            scores = {
                item_id: (1.0 - self.exploration_weight) * score
                + self.exploration_weight * trending.get(item_id, 0.0)
                for item_id, score in scores.items()
            }
        excluded = set(profile.liked_item_ids)
        excluded.update(exclude_item_ids or set())
        ranked = sorted(
            (
                Recommendation(item_id=item_id, score=float(score))
                for item_id, score in scores.items()
                if item_id not in excluded
            ),
            key=lambda recommendation: (-recommendation.score, recommendation.item_id),
        )
        return ranked[:k]

    def recommend_for_new_item(self, item_id: int, text: str, k: int = 10) -> list[Recommendation]:
        """Find existing catalogue items similar to an unseen metadata-only item."""

        encoder = self.content_model.encoder
        if not hasattr(encoder, "transform"):
            raise RuntimeError("The configured encoder cannot transform new-item text")
        vector = encoder.transform([text])
        scores = cosine_similarity(vector, encoder.matrix).ravel()
        popularity = self._normalise(self.popularity_model.item_scores)
        combined = {
            existing_id: 0.80 * float(score) + 0.20 * popularity.get(existing_id, 0.0)
            for existing_id, score in zip(self.item_ids, scores, strict=True)
        }
        return sorted(
            (
                Recommendation(item_id=existing_id, score=score)
                for existing_id, score in combined.items()
                if existing_id != item_id
            ),
            key=lambda recommendation: (-recommendation.score, recommendation.item_id),
        )[:k]

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        profile = self.profiles.get(int(user_id))
        return {
            "model": "cold_start",
            "user_id": user_id,
            "item_id": item_id,
            "reason": "Recommended from onboarding preferences, metadata similarity, popularity, and controlled exploration.",
            "preferred_genres": sorted(profile.preferred_genres) if profile else [],
            "liked_item_ids": sorted(profile.liked_item_ids) if profile else [],
            "exploration_weight": self.exploration_weight,
        }
