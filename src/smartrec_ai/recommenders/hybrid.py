"""Weighted multi-source hybrid recommendation and grounded explanations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from smartrec_ai.recommenders.base import BaseRecommender, Recommendation
from smartrec_ai.recommenders.cold_start import ColdStartRecommender


class HybridRecommender(BaseRecommender):
    """Blend collaborative, content, popularity, and recency candidate sources."""

    model_name = "hybrid_weighted"

    def __init__(
        self,
        collaborative: BaseRecommender,
        content: BaseRecommender,
        popularity: BaseRecommender,
        trending: BaseRecommender,
        weights: dict[str, float] | None = None,
        candidate_pool: int = 50,
        score_normalization: str = "minmax",
        cold_start: ColdStartRecommender | None = None,
    ) -> None:
        super().__init__()
        self.components = {
            "collaborative": collaborative,
            "content": content,
            "popularity": popularity,
            "trending": trending,
        }
        self.weights = weights or {
            "collaborative": 0.50,
            "content": 0.25,
            "popularity": 0.15,
            "trending": 0.10,
        }
        if sum(self.weights.values()) <= 0:
            raise ValueError("Hybrid weights must have a positive total")
        if score_normalization not in {"minmax", "rank"}:
            raise ValueError("score_normalization must be minmax or rank")
        self.candidate_pool = candidate_pool
        self.score_normalization = score_normalization
        self.cold_start = cold_start
        self._last_contributions: dict[int, dict[int, dict[str, dict[str, float]]]] = {}

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        if items is None:
            raise ValueError("Hybrid recommendation requires item metadata")
        self._set_common_state(interactions)
        for component in self.components.values():
            component.fit(interactions, items)
        self.item_ids = list(self.components["popularity"].item_ids)
        self.is_fitted = True
        return self

    def _normalise(self, scores: dict[int, float]) -> dict[int, float]:
        if not scores:
            return {}
        if self.score_normalization == "rank":
            ranked = sorted(scores, key=lambda item_id: (-scores[item_id], item_id))
            denominator = max(len(ranked) - 1, 1)
            return {
                item_id: (len(ranked) - 1 - rank) / denominator
                for rank, item_id in enumerate(ranked)
            }
        values = np.asarray(list(scores.values()), dtype=float)
        minimum, maximum = float(values.min()), float(values.max())
        if maximum <= minimum:
            return {item_id: 0.5 for item_id in scores}
        return {
            item_id: (score - minimum) / (maximum - minimum) for item_id, score in scores.items()
        }

    def _blend_scores(
        self,
        user_id: int,
        candidate_ids: list[int],
        context: Mapping[str, Any] | None,
    ) -> tuple[dict[int, float], dict[int, dict[str, dict[str, float]]]]:
        final_scores = {item_id: 0.0 for item_id in candidate_ids}
        contributions: dict[int, dict[str, dict[str, float]]] = {
            item_id: {} for item_id in candidate_ids
        }
        for source_name, component in self.components.items():
            raw_scores = component.score(user_id, candidate_ids, context)
            normalised = self._normalise(raw_scores)
            weight = self.weights.get(source_name, 0.0)
            for item_id in candidate_ids:
                raw = float(raw_scores.get(item_id, 0.0))
                normalised_score = float(normalised.get(item_id, 0.0))
                weighted = weight * normalised_score
                final_scores[item_id] += weighted
                contributions[item_id][source_name] = {
                    "raw_score": raw,
                    "normalised_score": normalised_score,
                    "weighted_contribution": weighted,
                }
        return final_scores, contributions

    def _candidate_ids(
        self,
        user_id: int,
        context: Mapping[str, Any] | None,
        exclude_item_ids: set[int] | None,
    ) -> list[int]:
        candidates: set[int] = set()
        for component in self.components.values():
            candidates.update(
                recommendation.item_id
                for recommendation in component.recommend(
                    user_id,
                    k=self.candidate_pool,
                    context=context,
                    exclude_item_ids=exclude_item_ids,
                )
            )
        if not candidates:
            candidates.update(self.item_ids)
        excluded = self._exclude_for_user(user_id, exclude_item_ids)
        return sorted(candidates - excluded)

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        if self.cold_start is not None and int(user_id) not in self.user_history:
            if context:
                self.cold_start.register_user(
                    int(user_id),
                    preferred_genres=set(context.get("preferred_genres", [])),
                    liked_item_ids=set(context.get("liked_item_ids", [])),
                )
            return self.cold_start.recommend(int(user_id), k, exclude_item_ids)
        candidate_ids = self._candidate_ids(user_id, context, exclude_item_ids)
        final_scores, contributions = self._blend_scores(user_id, candidate_ids, context)
        self._last_contributions[int(user_id)] = contributions
        return self._rank_score_map(final_scores, user_id, k, exclude_item_ids)

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        self._check_fitted()
        final_scores, _ = self._blend_scores(user_id, item_ids, context)
        return final_scores

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        self._check_fitted()
        if int(user_id) not in self._last_contributions:
            self.recommend(user_id, k=self.candidate_pool)
        contribution = self._last_contributions.get(int(user_id), {}).get(int(item_id), {})
        if not contribution:
            contribution = self._blend_scores(user_id, [int(item_id)], None)[1].get(
                int(item_id), {}
            )
        best_source = max(
            contribution,
            key=lambda source: contribution[source]["weighted_contribution"],
            default="popularity",
        )
        reasons = {
            "collaborative": "users or items with similar interaction patterns",
            "content": "metadata similar to the user's history",
            "popularity": "strong catalogue-wide interaction demand",
            "trending": "recently strong interaction demand",
        }
        return {
            "model": self.model_name,
            "user_id": user_id,
            "item_id": item_id,
            "primary_signal": best_source,
            "reason": f"Recommended because of {reasons.get(best_source, best_source)}.",
            "signal_contributions": contribution,
        }
