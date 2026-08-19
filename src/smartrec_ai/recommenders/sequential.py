"""Session-aware sequential recommendation with higher-order transitions."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from smartrec_ai.recommenders.base import BaseRecommender, Recommendation


class SessionSequentialRecommender(BaseRecommender):
    """Recency-weighted first/second-order next-item recommender.

    This is a transparent CPU session model: it learns short sequential
    patterns from the training timeline, supports live session state, and
    falls back to recency-weighted popularity for cold sessions. The model is
    intentionally inspectable and provides the next-step baseline against
    which a future GRU/Transformer implementation can be compared.
    """

    model_name = "session_sequential"

    def __init__(
        self,
        max_history: int = 20,
        first_order_weight: float = 0.30,
        second_order_weight: float = 0.50,
        recency_weight: float = 0.10,
        popularity_weight: float = 0.10,
        transition_horizon: int = 3,
        recency_half_life_days: float = 30.0,
    ) -> None:
        super().__init__()
        if max_history < 1 or transition_horizon < 1:
            raise ValueError("max_history and transition_horizon must be positive")
        if recency_half_life_days <= 0:
            raise ValueError("recency_half_life_days must be positive")
        weights = [first_order_weight, second_order_weight, recency_weight, popularity_weight]
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("Sequential signal weights must be non-negative with positive total")
        self.max_history = max_history
        self.first_order_weight = first_order_weight
        self.second_order_weight = second_order_weight
        self.recency_weight = recency_weight
        self.popularity_weight = popularity_weight
        self.transition_horizon = transition_horizon
        self.recency_half_life_days = recency_half_life_days
        self.user_sequences: dict[int, list[int]] = {}
        self.first_order: dict[int, dict[int, float]] = defaultdict(dict)
        self.second_order: dict[tuple[int, int], dict[int, float]] = defaultdict(dict)
        self.item_popularity: dict[int, float] = {}
        self.item_recency: dict[int, float] = {}
        self.sessions: dict[str, list[int]] = {}
        self.latest_timestamp = 0.0
        self.transition_count = 0

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        """Fit transition statistics using only the supplied historical timeline."""

        del items
        if {"userId", "movieId"} - set(interactions.columns):
            raise ValueError("Sequential recommendation requires userId and movieId columns")
        if "timestamp" not in interactions:
            raise ValueError("Sequential recommendation requires timestamp ordering")
        self._set_common_state(interactions)
        ordered = interactions.sort_values(["userId", "timestamp", "movieId"])
        self.latest_timestamp = float(ordered["timestamp"].max())
        self.user_sequences = {
            int(user_id): [int(item_id) for item_id in group["movieId"]]
            for user_id, group in ordered.groupby("userId", sort=True)
        }
        self.item_popularity = {
            int(item_id): float(count)
            for item_id, count in ordered.groupby("movieId").size().items()
        }
        ages = (self.latest_timestamp - ordered["timestamp"].astype(float)) / 86_400.0
        decay = np.exp(
            np.clip(-np.log(2.0) * np.maximum(ages, 0.0) / self.recency_half_life_days, -20.0, 0.0)
        )
        recency_frame = ordered.assign(_decay=decay)
        self.item_recency = {
            int(item_id): float(value)
            for item_id, value in recency_frame.groupby("movieId")["_decay"].sum().items()
        }
        self.first_order = defaultdict(dict)
        self.second_order = defaultdict(dict)
        self.transition_count = 0
        for sequence in self.user_sequences.values():
            self._fit_sequence(sequence)
        self.is_fitted = True
        return self

    def _fit_sequence(self, sequence: list[int]) -> None:
        for index in range(len(sequence) - 1):
            source = sequence[index]
            for distance in range(1, min(self.transition_horizon, len(sequence) - index - 1) + 1):
                target = sequence[index + distance]
                weight = 1.0 / float(distance)
                self.first_order[source][target] = (
                    self.first_order[source].get(target, 0.0) + weight
                )
                self.transition_count += 1
        for index in range(2, len(sequence)):
            context = (sequence[index - 2], sequence[index - 1])
            self.second_order[context][sequence[index]] = (
                self.second_order[context].get(sequence[index], 0.0) + 1.0
            )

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

    @staticmethod
    def _distribution(counter: Mapping[int, float]) -> dict[int, float]:
        total = float(sum(counter.values()))
        if total <= 0:
            return {}
        return {int(item_id): float(value / total) for item_id, value in counter.items()}

    def register_session(self, session_id: str, item_ids: list[int] | None = None) -> list[int]:
        """Create or replace a live session with known catalogue items."""

        self._check_fitted()
        sequence = [int(item_id) for item_id in (item_ids or []) if int(item_id) in self.item_ids]
        self.sessions[str(session_id)] = sequence[-self.max_history :]
        return list(self.sessions[str(session_id)])

    def update_session(self, session_id: str, item_id: int) -> list[int]:
        """Append one observed event to live session state."""

        self._check_fitted()
        sequence = self.sessions.setdefault(str(session_id), [])
        if int(item_id) in self.item_ids:
            sequence.append(int(item_id))
            del sequence[: -self.max_history]
        return list(sequence)

    def _sequence_for_user(self, user_id: int, context: Mapping[str, Any] | None) -> list[int]:
        context = context or {}
        if "session_item_ids" in context:
            values = context.get("session_item_ids", [])
            return [int(item_id) for item_id in values if int(item_id) in self.item_ids][
                -self.max_history :
            ]
        session_id = context.get("session_id")
        if session_id is not None and str(session_id) in self.sessions:
            return list(self.sessions[str(session_id)])[-self.max_history :]
        return self.user_sequences.get(int(user_id), [])[-self.max_history :]

    def _score_sequence(self, sequence: list[int]) -> dict[int, float]:
        first = self._distribution(self.first_order.get(sequence[-1], {})) if sequence else {}
        second = (
            self._distribution(self.second_order.get((sequence[-2], sequence[-1]), {}))
            if len(sequence) >= 2
            else {}
        )
        first = self._normalise(first)
        second = self._normalise(second)
        recency = self._normalise(self.item_recency)
        popularity = self._normalise(self.item_popularity)
        scores: dict[int, float] = {}
        for item_id in self.item_ids:
            score = (
                self.first_order_weight * first.get(item_id, 0.0)
                + self.second_order_weight * second.get(item_id, 0.0)
                + self.recency_weight * recency.get(item_id, 0.0)
                + self.popularity_weight * popularity.get(item_id, 0.0)
            )
            scores[item_id] = float(score)
        return scores

    def recommend_session(
        self,
        session_id: str,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Recommend from live session state, supporting cold sessions."""

        sequence = self._sequence_for_user(-1, {**(context or {}), "session_id": session_id})
        excluded = set(sequence)
        excluded.update(exclude_item_ids or set())
        scores = self._score_sequence(sequence)
        ranked = sorted(
            (
                Recommendation(item_id=item_id, score=score)
                for item_id, score in scores.items()
                if item_id not in excluded
            ),
            key=lambda recommendation: (-recommendation.score, recommendation.item_id),
        )
        return ranked[:k]

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Return next-item recommendations for a user or active session."""

        self._check_fitted()
        sequence = self._sequence_for_user(user_id, context)
        excluded = self._exclude_for_user(user_id, exclude_item_ids)
        if context and context.get("session_item_ids"):
            excluded.update(int(item_id) for item_id in context["session_item_ids"])
        scores = self._score_sequence(sequence)
        ranked = sorted(
            (
                Recommendation(item_id=item_id, score=score)
                for item_id, score in scores.items()
                if item_id not in excluded
            ),
            key=lambda recommendation: (-recommendation.score, recommendation.item_id),
        )
        return ranked[:k]

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        """Score explicit candidates under the current sequence context."""

        self._check_fitted()
        scores = self._score_sequence(self._sequence_for_user(user_id, context))
        return {int(item_id): scores.get(int(item_id), 0.0) for item_id in item_ids}

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        """Explain the sequential evidence used for an item."""

        self._check_fitted()
        sequence = self._sequence_for_user(user_id, None)
        last_item = sequence[-1] if sequence else None
        suffix = (sequence[-2], sequence[-1]) if len(sequence) >= 2 else None
        first_evidence = (
            float(self._distribution(self.first_order.get(last_item, {})).get(int(item_id), 0.0))
            if last_item is not None
            else 0.0
        )
        second_evidence = (
            float(self._distribution(self.second_order.get(suffix, {})).get(int(item_id), 0.0))
            if suffix is not None
            else 0.0
        )
        if second_evidence > 0:
            reason = "Recommended because it commonly follows the user's recent two-item sequence."
        elif first_evidence > 0:
            reason = "Recommended because it commonly follows the user's most recent item."
        else:
            reason = "Recommended from recency-weighted catalogue popularity for a cold sequence."
        return {
            "model": self.model_name,
            "user_id": user_id,
            "item_id": item_id,
            "reason": reason,
            "last_item_id": last_item,
            "recent_sequence": sequence,
            "first_order_probability": first_evidence,
            "second_order_probability": second_evidence,
            "transition_count": self.transition_count,
        }
