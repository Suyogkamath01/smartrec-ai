"""MMR and exposure-aware recommendation reranking."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from smartrec_ai.features.text import TfidfTextEncoder
from smartrec_ai.recommenders.base import BaseRecommender, Recommendation


class DiversityReranker(BaseRecommender):
    """Rerank a candidate model for relevance, diversity, novelty, and exposure."""

    model_name = "mmr_exposure_reranker"

    def __init__(
        self,
        base_recommender: BaseRecommender,
        candidate_pool: int = 50,
        mmr_lambda: float = 0.75,
        novelty_weight: float = 0.05,
        long_tail_weight: float = 0.05,
        serendipity_weight: float = 0.05,
        max_items_per_category: int = 3,
        max_text_features: int = 20_000,
    ) -> None:
        super().__init__()
        if candidate_pool < 1 or max_items_per_category < 1:
            raise ValueError("candidate_pool and max_items_per_category must be positive")
        if not 0 <= mmr_lambda <= 1:
            raise ValueError("mmr_lambda must be between 0 and 1")
        if any(weight < 0 for weight in (novelty_weight, long_tail_weight, serendipity_weight)):
            raise ValueError("diversity weights must be non-negative")
        self.base_recommender = base_recommender
        self.candidate_pool = candidate_pool
        self.mmr_lambda = mmr_lambda
        self.novelty_weight = novelty_weight
        self.long_tail_weight = long_tail_weight
        self.serendipity_weight = serendipity_weight
        self.max_items_per_category = max_items_per_category
        self.max_text_features = max_text_features
        self.encoder = TfidfTextEncoder(max_features=max_text_features, min_df=1)
        self.text_svd: TruncatedSVD | None = None
        self.item_to_index: dict[int, int] = {}
        self.item_vectors: Any = None
        self.item_genres: dict[int, set[str]] = {}
        self.item_popularity: dict[int, int] = {}
        self.long_tail_cutoff = 1
        self._last_details: dict[int, dict[int, dict[str, float]]] = {}

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        """Fit the base model and catalogue-side diversity statistics."""

        if items is None or "movieId" not in items:
            raise ValueError("Diversity reranking requires item metadata")
        self.base_recommender.fit(interactions, items)
        self._set_common_state(interactions)
        self.item_ids = list(self.base_recommender.item_ids)
        catalogue = items[items["movieId"].isin(self.item_ids)].copy()
        catalogue = catalogue.set_index("movieId").reindex(self.item_ids).reset_index()
        if "text" not in catalogue:
            title = catalogue.get("title", pd.Series("", index=catalogue.index)).fillna("")
            genres = catalogue.get("genres", pd.Series("", index=catalogue.index)).fillna("")
            catalogue["text"] = title.astype(str) + " genres " + genres.astype(str)
        self.encoder.fit(catalogue[["movieId", "text"]])
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.item_ids)}
        matrix = self.encoder.matrix
        if matrix.shape[0] > 1 and matrix.shape[1] > 1:
            components = min(64, matrix.shape[0] - 1, matrix.shape[1])
            self.text_svd = TruncatedSVD(n_components=max(1, components), random_state=42)
            self.item_vectors = self.text_svd.fit_transform(matrix).astype(np.float32)
        else:
            self.item_vectors = matrix.toarray().astype(np.float32)
        if "genres" in catalogue:
            self.item_genres = {
                int(row.movieId): {
                    value.lower()
                    for value in str(row.genres).split("|")
                    if value and value != "(no genres listed)"
                }
                for row in catalogue[["movieId", "genres"]].itertuples(index=False)
            }
        self.item_popularity = {
            int(item_id): int(count)
            for item_id, count in interactions.groupby("movieId").size().items()
        }
        counts = np.asarray(list(self.item_popularity.values()), dtype=float)
        self.long_tail_cutoff = max(1, int(np.percentile(counts, 25))) if len(counts) else 1
        self._candidate_cache: dict[int, list[Recommendation]] = {}
        self.is_fitted = True
        return self

    @staticmethod
    def _normalise(scores: Mapping[int, float]) -> dict[int, float]:
        if not scores:
            return {}
        values = np.asarray(list(scores.values()), dtype=float)
        minimum, maximum = float(values.min()), float(values.max())
        if maximum <= minimum:
            return {int(item_id): 0.5 for item_id in scores}
        return {
            int(item_id): float((score - minimum) / (maximum - minimum))
            for item_id, score in scores.items()
        }

    def _similarity(self, left: int, right: int) -> float:
        left_index = self.item_to_index.get(int(left))
        right_index = self.item_to_index.get(int(right))
        if left_index is None or right_index is None:
            return 0.0
        return float(
            cosine_similarity(self.item_vectors[[left_index]], self.item_vectors[[right_index]])[
                0, 0
            ]
        )

    def _serendipity(self, item_id: int, history: set[int]) -> float:
        if not history:
            return 0.5
        similarity = max((self._similarity(item_id, past) for past in history), default=0.0)
        return float(np.clip(1.0 - similarity, 0.0, 1.0))

    def _policy(
        self,
        user_id: int,
        context: Mapping[str, Any] | None,
        mmr_lambda: float | None,
    ) -> dict[str, float]:
        """Return the reranking policy used for one request.

        The base policy is intentionally static. Research subclasses can
        override this hook without duplicating the greedy MMR implementation.
        """

        del user_id, context
        effective_lambda = self.mmr_lambda if mmr_lambda is None else float(mmr_lambda)
        if not 0.0 <= effective_lambda <= 1.0:
            raise ValueError("context diversity_lambda must be between 0 and 1")
        return {
            "effective_lambda": effective_lambda,
            "long_tail_weight": self.long_tail_weight,
            "long_tail_target": 0.0,
        }

    def _prefix_exposure_bonus(
        self,
        item_id: int,
        selected: list[int],
        k: int,
        long_tail: Mapping[int, float],
        policy: Mapping[str, float],
    ) -> float:
        """Return an optional prefix-aware exposure adjustment."""

        del item_id, selected, k, long_tail, policy
        return 0.0

    def _rerank(
        self,
        user_id: int,
        candidates: list[Recommendation],
        k: int,
        exclude_item_ids: set[int] | None = None,
        mmr_lambda: float | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> list[Recommendation]:
        policy = self._policy(user_id, context, mmr_lambda)
        effective_lambda = policy["effective_lambda"]
        long_tail_weight = policy["long_tail_weight"]
        base_scores = {candidate.item_id: candidate.score for candidate in candidates}
        relevance = self._normalise(base_scores)
        candidate_ids = list(base_scores)
        candidate_indices = [self.item_to_index[item_id] for item_id in candidate_ids]
        candidate_matrix = self.item_vectors[candidate_indices]
        similarity_matrix = cosine_similarity(candidate_matrix)
        candidate_positions = {item_id: position for position, item_id in enumerate(candidate_ids)}
        total_popularity = max(sum(self.item_popularity.values()), 1)
        novelty = {
            item_id: float(
                -np.log2(self.item_popularity.get(item_id, 1) / total_popularity)
                / max(-np.log2(1.0 / total_popularity), 1.0)
            )
            for item_id in base_scores
        }
        long_tail = {
            item_id: float(self.item_popularity.get(item_id, 0) <= self.long_tail_cutoff)
            for item_id in base_scores
        }
        history = self.user_history.get(int(user_id), set())
        history_indices = [
            self.item_to_index[item] for item in history if item in self.item_to_index
        ]
        if history_indices:
            history_similarity = cosine_similarity(
                candidate_matrix, self.item_vectors[history_indices]
            )
            serendipity_scores = {
                item_id: float(np.clip(1.0 - history_similarity[position].max(), 0.0, 1.0))
                for item_id, position in candidate_positions.items()
            }
        else:
            serendipity_scores = {item_id: 0.5 for item_id in candidate_ids}
        selected: list[int] = []
        details: dict[int, dict[str, float]] = {}
        excluded = set(exclude_item_ids or set())
        remaining = {item_id for item_id in base_scores if item_id not in excluded}
        category_counts: dict[str, int] = {}
        while remaining and len(selected) < k:
            eligible = [
                item_id
                for item_id in remaining
                if not any(
                    category_counts.get(category, 0) >= self.max_items_per_category
                    for category in self.item_genres.get(item_id, set())
                )
            ]
            pool = eligible or list(remaining)
            best_item: int | None = None
            best_score = float("-inf")
            for item_id in pool:
                item_position = candidate_positions[item_id]
                redundancy = max(
                    (
                        float(similarity_matrix[item_position, candidate_positions[selected_item]])
                        for selected_item in selected
                    ),
                    default=0.0,
                )
                serendipity = serendipity_scores[item_id]
                adaptive_long_tail_bonus = self._prefix_exposure_bonus(
                    item_id, selected, k, long_tail, policy
                )
                score = (
                    effective_lambda * relevance.get(item_id, 0.0)
                    - (1.0 - effective_lambda) * redundancy
                    + self.novelty_weight * novelty.get(item_id, 0.0)
                    + long_tail_weight * long_tail.get(item_id, 0.0)
                    + self.serendipity_weight * serendipity
                    + adaptive_long_tail_bonus
                )
                if score > best_score or (score == best_score and item_id < (best_item or item_id)):
                    best_item = item_id
                    best_score = score
                    details[item_id] = {
                        "relevance": relevance.get(item_id, 0.0),
                        "redundancy": redundancy,
                        "novelty": novelty.get(item_id, 0.0),
                        "long_tail": long_tail.get(item_id, 0.0),
                        "serendipity": serendipity,
                        "adaptive_long_tail_bonus": adaptive_long_tail_bonus,
                        **policy,
                        "rerank_score": score,
                    }
            if best_item is None:
                break
            selected.append(best_item)
            remaining.remove(best_item)
            for category in self.item_genres.get(best_item, set()):
                category_counts[category] = category_counts.get(category, 0) + 1
        self._last_details[int(user_id)] = details
        return [
            Recommendation(item_id=item_id, score=float(len(selected) - rank))
            for rank, item_id in enumerate(selected)
        ]

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Generate a candidate pool and apply greedy MMR reranking."""

        self._check_fitted()
        use_cache = not context and not exclude_item_ids
        if use_cache and int(user_id) in self._candidate_cache:
            candidates = self._candidate_cache[int(user_id)]
        else:
            candidates = self.base_recommender.recommend(
                user_id,
                k=max(k, self.candidate_pool),
                context=context,
                exclude_item_ids=exclude_item_ids,
            )
            if use_cache:
                self._candidate_cache[int(user_id)] = candidates
        requested_lambda = context.get("diversity_lambda") if context else None
        return self._rerank(
            user_id,
            candidates,
            k,
            exclude_item_ids,
            requested_lambda,
            context,
        )

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        """Expose base scores for use by downstream ranking components."""

        self._check_fitted()
        return self.base_recommender.score(user_id, item_ids, context)

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        """Return base evidence and measurable diversity contributions."""

        self._check_fitted()
        if int(user_id) not in self._last_details:
            self.recommend(user_id, k=self.candidate_pool)
        return {
            "model": self.model_name,
            "user_id": user_id,
            "item_id": item_id,
            "base_explanation": self.base_recommender.explain(user_id, item_id),
            "diversity_parameters": {
                "mmr_lambda": self.mmr_lambda,
                "novelty_weight": self.novelty_weight,
                "long_tail_weight": self.long_tail_weight,
                "serendipity_weight": self.serendipity_weight,
                "max_items_per_category": self.max_items_per_category,
            },
            "rerank_contributions": self._last_details.get(int(user_id), {}).get(int(item_id), {}),
        }


class AdaptiveExposureReranker(DiversityReranker):
    """Adaptive context/exposure-aware extension of the MMR reranker.

    This is the project's focused research contribution. It changes the
    relevance/diversity policy per request using only observable, non-sensitive
    signals: user-history sparsity, explicit session length, and the popularity
    profile of the user's history. It then applies a prefix-aware long-tail
    exposure bonus so the target is treated as a list-level policy rather than
    a static item feature. The standard MMR reranker remains the default.
    """

    model_name = "adaptive_context_exposure_reranker"

    def __init__(
        self,
        base_recommender: BaseRecommender,
        activity_reference: int = 10,
        session_reference: int = 5,
        sparse_user_lambda_delta: float = 0.15,
        short_session_lambda_delta: float = 0.10,
        base_long_tail_target: float = 0.25,
        long_tail_target_boost: float = 0.15,
        exposure_balance_weight: float = 0.20,
        **kwargs: Any,
    ) -> None:
        super().__init__(base_recommender, **kwargs)
        if activity_reference < 1 or session_reference < 1:
            raise ValueError("activity_reference and session_reference must be positive")
        if not 0 <= base_long_tail_target <= 1 or not 0 <= long_tail_target_boost <= 1:
            raise ValueError("long-tail targets must be between 0 and 1")
        if any(
            value < 0
            for value in (
                sparse_user_lambda_delta,
                short_session_lambda_delta,
                exposure_balance_weight,
            )
        ):
            raise ValueError("adaptive reranking weights must be non-negative")
        self.activity_reference = activity_reference
        self.session_reference = session_reference
        self.sparse_user_lambda_delta = sparse_user_lambda_delta
        self.short_session_lambda_delta = short_session_lambda_delta
        self.base_long_tail_target = base_long_tail_target
        self.long_tail_target_boost = long_tail_target_boost
        self.exposure_balance_weight = exposure_balance_weight

    def _policy(
        self,
        user_id: int,
        context: Mapping[str, Any] | None,
        mmr_lambda: float | None,
    ) -> dict[str, float]:
        base = super()._policy(user_id, context, mmr_lambda)
        history = self.user_history.get(int(user_id), set())
        sparsity = max(
            0.0,
            1.0 - min(len(history) / float(self.activity_reference), 1.0),
        )
        session_length = 0
        if context is not None and context.get("session_length") is not None:
            try:
                session_length = max(0, int(context["session_length"]))
            except (TypeError, ValueError):
                session_length = 0
        short_session = (
            max(0.0, 1.0 - min(session_length / float(self.session_reference), 1.0))
            if context is not None and "session_length" in context
            else 0.0
        )
        effective_lambda = np.clip(
            base["effective_lambda"]
            - self.sparse_user_lambda_delta * sparsity
            - self.short_session_lambda_delta * short_session,
            0.0,
            1.0,
        )
        history_popularity = [
            self.item_popularity.get(item_id, 0)
            for item_id in history
            if item_id in self.item_popularity
        ]
        max_popularity = max(self.item_popularity.values(), default=1)
        popularity_affinity = (
            float(np.mean(np.asarray(history_popularity, dtype=float) / max_popularity))
            if history_popularity
            else 0.0
        )
        target = np.clip(
            self.base_long_tail_target + self.long_tail_target_boost * popularity_affinity,
            0.0,
            1.0,
        )
        return {
            **base,
            "effective_lambda": float(effective_lambda),
            "long_tail_target": float(target),
            "history_sparsity": float(sparsity),
            "short_session_signal": float(short_session),
            "popularity_affinity": float(popularity_affinity),
        }

    def _prefix_exposure_bonus(
        self,
        item_id: int,
        selected: list[int],
        k: int,
        long_tail: Mapping[int, float],
        policy: Mapping[str, float],
    ) -> float:
        if not long_tail.get(item_id, 0.0):
            return 0.0
        current_share = (
            sum(long_tail.get(selected_item, 0.0) for selected_item in selected) / len(selected)
            if selected
            else 0.0
        )
        deficit = max(policy.get("long_tail_target", 0.0) - current_share, 0.0)
        position_pressure = 1.0 + len(selected) / max(k, 1)
        return float(self.exposure_balance_weight * deficit * position_pressure)

    def policy_snapshot(
        self, user_id: int, context: Mapping[str, Any] | None = None
    ) -> dict[str, float]:
        """Expose the adaptive policy for audit tables and research plots."""

        return self._policy(user_id, context, None)

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        result = super().explain(user_id, item_id)
        result["adaptive_policy"] = self.policy_snapshot(user_id)
        return result
