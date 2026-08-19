"""Shared contracts for offline and online recommender implementations."""

from __future__ import annotations

import pickle  # nosec B403
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import pandas as pd


@dataclass(frozen=True, slots=True)
class Recommendation:
    """One scored recommendation returned by a model."""

    item_id: int
    score: float


class BaseRecommender(ABC):
    """Minimal model interface used by all baseline recommenders."""

    model_name: str = "base"

    def __init__(self) -> None:
        self.is_fitted = False
        self.item_ids: list[int] = []
        self.user_history: dict[int, set[int]] = {}

    @abstractmethod
    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        """Fit the recommender using interactions available before evaluation."""

    @abstractmethod
    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Return at most ``k`` ranked, unseen items for a user."""

    @abstractmethod
    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        """Score a specified set of candidate items."""

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        """Return a factual baseline explanation from model signals."""

        self._check_fitted()
        return {
            "model": self.model_name,
            "item_id": item_id,
            "user_id": user_id,
            "reason": "The item is ranked by this model's learned or aggregated score.",
        }

    def save(self, path: Path) -> None:
        """Serialize a fitted model for reproducible reuse."""

        self._check_fitted()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Load a serialized instance and verify its type."""

        with path.open("rb") as handle:
            loaded = pickle.load(handle)  # nosec B301
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__}, received {type(loaded).__name__}")
        return loaded

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError(f"{self.model_name} must be fitted before use")

    def _set_common_state(self, interactions: pd.DataFrame) -> None:
        required = {"userId", "movieId"}
        missing = required - set(interactions.columns)
        if missing:
            raise ValueError(f"Interactions are missing required columns: {sorted(missing)}")
        self.item_ids = sorted(int(item_id) for item_id in interactions["movieId"].unique())
        grouped = interactions.groupby("userId")["movieId"]
        self.user_history = {
            int(user_id): {int(item_id) for item_id in item_values}
            for user_id, item_values in grouped
        }

    def _exclude_for_user(
        self,
        user_id: int,
        exclude_item_ids: set[int] | None,
    ) -> set[int]:
        excluded = set(self.user_history.get(int(user_id), set()))
        if exclude_item_ids:
            excluded.update(int(item_id) for item_id in exclude_item_ids)
        return excluded

    def _rank_score_map(
        self,
        scores: Mapping[int, float],
        user_id: int,
        k: int,
        exclude_item_ids: set[int] | None,
    ) -> list[Recommendation]:
        if k < 1:
            return []
        excluded = self._exclude_for_user(user_id, exclude_item_ids)
        ranked = sorted(
            (
                Recommendation(item_id=int(item_id), score=float(score))
                for item_id, score in scores.items()
                if int(item_id) not in excluded
            ),
            key=lambda recommendation: (-recommendation.score, recommendation.item_id),
        )
        return ranked[:k]
