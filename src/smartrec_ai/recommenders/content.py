"""Metadata-driven content recommendation over item text embeddings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from smartrec_ai.features.text import SentenceTransformerTextEncoder, TfidfTextEncoder
from smartrec_ai.recommenders.base import BaseRecommender, Recommendation


class ContentBasedRecommender(BaseRecommender):
    """User-profile content recommender with exact semantic similar-item search."""

    model_name = "content_tfidf"

    def __init__(self, encoder: TfidfTextEncoder | SentenceTransformerTextEncoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.item_to_index: dict[int, int] = {}
        self.user_to_index: dict[int, int] = {}
        self.item_metadata: pd.DataFrame | None = None
        self.user_profiles: Any = None
        self.popularity_scores: dict[int, float] = {}

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        if items is None:
            raise ValueError("Content-based recommendation requires item metadata")
        self._set_common_state(interactions)
        self.item_metadata = items.copy()
        self.encoder.fit(self.item_metadata)
        self.item_ids = list(self.encoder.item_ids)
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.item_ids)}
        self.model_name = f"content_{self.encoder.encoder_name}"
        self.index_to_item = self.item_ids
        self._fit_user_profiles(interactions)
        counts = interactions["movieId"].value_counts(normalize=True)
        self.popularity_scores = {int(item_id): float(score) for item_id, score in counts.items()}
        self.is_fitted = True
        return self

    def _fit_user_profiles(self, interactions: pd.DataFrame) -> None:
        self.index_to_user = sorted(int(user_id) for user_id in interactions["userId"].unique())
        self.user_to_index = {user_id: index for index, user_id in enumerate(self.index_to_user)}
        usable = interactions[interactions["movieId"].isin(self.item_to_index)].copy()
        rows = usable["userId"].map(self.user_to_index).to_numpy()
        columns = usable["movieId"].map(self.item_to_index).to_numpy()
        if "rating" in usable:
            values = np.clip(usable["rating"].to_numpy(dtype=np.float32) / 5.0, 0.1, 1.0)
        else:
            values = np.ones(len(usable), dtype=np.float32)
        user_item = csr_matrix(
            (values, (rows, columns)),
            shape=(len(self.index_to_user), len(self.item_ids)),
            dtype=np.float32,
        )
        self.user_profiles = user_item @ self.encoder.matrix

    def _all_scores(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        if index is None:
            return np.asarray(
                [self.popularity_scores.get(item_id, 0.0) for item_id in self.item_ids]
            )
        profile = self.user_profiles[index]
        scores = profile @ self.encoder.matrix.T
        if hasattr(scores, "toarray"):
            return np.asarray(scores.toarray()).ravel()
        return np.asarray(scores).ravel()

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        scores = {
            item_id: float(score)
            for item_id, score in zip(self.item_ids, self._all_scores(user_id), strict=True)
        }
        return self._rank_score_map(scores, user_id, k, exclude_item_ids)

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        self._check_fitted()
        scores = {
            item_id: float(score)
            for item_id, score in zip(self.item_ids, self._all_scores(user_id), strict=True)
        }
        return {int(item_id): scores.get(int(item_id), 0.0) for item_id in item_ids}

    def similar_items(self, item_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Return content-nearest items, excluding the query item."""

        self._check_fitted()
        return self.encoder.similar_items(item_id, k)

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        """Ground an explanation in the most similar consumed item."""

        self._check_fitted()
        target_index = self.item_to_index.get(int(item_id))
        history = self.user_history.get(int(user_id), set())
        if target_index is None or not history:
            return {
                "model": self.model_name,
                "user_id": user_id,
                "item_id": item_id,
                "reason": "The item is selected from the content catalogue prior.",
                "supporting_item_id": None,
                "similarity": 0.0,
            }
        history_indices = [
            self.item_to_index[item] for item in history if item in self.item_to_index
        ]
        if not history_indices:
            return {
                "model": self.model_name,
                "user_id": user_id,
                "item_id": item_id,
                "reason": "The item has content metadata but no comparable item in the user's profile.",
                "supporting_item_id": None,
                "similarity": 0.0,
            }
        target_vector = self.encoder.matrix[target_index]
        history_vectors = self.encoder.matrix[history_indices]
        if hasattr(target_vector, "toarray"):
            similarities = cosine_similarity(target_vector, history_vectors).ravel()
        else:
            similarities = np.asarray(history_vectors @ target_vector).ravel()
        best_position = int(np.argmax(similarities))
        supporting_item = self.item_ids[history_indices[best_position]]
        return {
            "model": self.model_name,
            "user_id": user_id,
            "item_id": item_id,
            "reason": "Recommended because its metadata is semantically similar to an item in the user's history.",
            "supporting_item_id": supporting_item,
            "similarity": float(similarities[best_position]),
        }
