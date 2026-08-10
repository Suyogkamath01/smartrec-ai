"""CPU-compatible two-tower retrieval with sampled pairwise training."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from smartrec_ai.features.text import TfidfTextEncoder
from smartrec_ai.recommenders.base import BaseRecommender, Recommendation
from smartrec_ai.retrieval.index import VectorIndex


def _normalise(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float32)
    return values / max(float(np.linalg.norm(values)), 1e-12)


class TwoTowerRetriever(BaseRecommender):
    """Learn separate user and item representations for candidate retrieval.

    The user tower combines a learned user ID vector with a recency-weighted
    mean of interacted item vectors. The item tower combines a learned item ID
    vector with a compressed TF-IDF metadata representation. Training uses a
    deterministic BPR-style sampled pairwise objective. Retrieval uses an
    exact inner-product index by default and transparently upgrades to FAISS
    when requested and installed.
    """

    model_name = "two_tower_retrieval"

    def __init__(
        self,
        embedding_dimension: int = 32,
        content_dimension: int | None = None,
        epochs: int = 3,
        negative_samples: int = 2,
        learning_rate: float = 0.03,
        regularization: float = 1e-4,
        history_weight: float = 0.35,
        content_weight: float = 0.25,
        positive_rating_threshold: float = 4.0,
        candidate_k: int = 50,
        index_backend: str = "exact",
        max_text_features: int = 20_000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if embedding_dimension < 2:
            raise ValueError("embedding_dimension must be at least 2")
        if epochs < 1 or negative_samples < 1 or candidate_k < 1:
            raise ValueError("epochs, negative_samples, and candidate_k must be positive")
        if not 0 <= history_weight <= 2 or not 0 <= content_weight <= 2:
            raise ValueError("history_weight and content_weight must be between 0 and 2")
        self.embedding_dimension = embedding_dimension
        self.content_dimension = content_dimension or embedding_dimension
        self.epochs = epochs
        self.negative_samples = negative_samples
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.history_weight = history_weight
        self.content_weight = content_weight
        self.positive_rating_threshold = positive_rating_threshold
        self.candidate_k = candidate_k
        self.index_backend = index_backend
        self.max_text_features = max_text_features
        self.seed = seed
        self.user_ids: list[int] = []
        self.user_to_index: dict[int, int] = {}
        self.item_to_index: dict[int, int] = {}
        self.user_embeddings = np.empty((0, embedding_dimension), dtype=np.float32)
        self.item_embeddings = np.empty((0, embedding_dimension), dtype=np.float32)
        self.item_content_features = np.empty((0, embedding_dimension), dtype=np.float32)
        self.user_history_indices: dict[int, np.ndarray] = {}
        self.user_history_weights: dict[int, np.ndarray] = {}
        self.text_encoder = TfidfTextEncoder(max_features=max_text_features, min_df=1)
        self.text_svd: TruncatedSVD | None = None
        self.vector_index = VectorIndex(index_backend)
        self.training_loss: list[float] = []

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        """Fit towers on the chronological training interactions only."""

        if items is None or "movieId" not in items:
            raise ValueError("Two-tower retrieval requires item metadata")
        self._set_common_state(interactions)
        self.user_ids = sorted(int(user_id) for user_id in interactions["userId"].unique())
        self.user_to_index = {user_id: index for index, user_id in enumerate(self.user_ids)}
        self.item_ids = sorted(int(item_id) for item_id in self.item_ids)
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.item_ids)}
        catalogue = items[items["movieId"].isin(self.item_ids)].copy()
        catalogue = catalogue.set_index("movieId").reindex(self.item_ids).reset_index()
        if catalogue["movieId"].isna().any():
            raise ValueError("Item metadata is missing a training-catalogue item")
        if "text" not in catalogue:
            title = catalogue.get("title", pd.Series("", index=catalogue.index)).fillna("")
            genres = catalogue.get("genres", pd.Series("", index=catalogue.index)).fillna("")
            catalogue["text"] = title.astype(str) + " genres " + genres.astype(str)
        self._fit_content_features(catalogue)
        self._initialise_embeddings()
        self._build_histories(interactions)
        self._train(interactions)
        self._rebuild_index()
        self.is_fitted = True
        return self

    def _fit_content_features(self, items: pd.DataFrame) -> None:
        self.text_encoder.fit(items[["movieId", "text"]])
        matrix = self.text_encoder.matrix
        if matrix.shape[0] < 2 or matrix.shape[1] < 2:
            dense = matrix.toarray()
        else:
            components = min(self.content_dimension, matrix.shape[0] - 1, matrix.shape[1])
            self.text_svd = TruncatedSVD(n_components=max(1, components), random_state=self.seed)
            dense = self.text_svd.fit_transform(matrix)
        features = np.zeros((len(items), self.embedding_dimension), dtype=np.float32)
        width = min(features.shape[1], dense.shape[1])
        features[:, :width] = np.asarray(dense[:, :width], dtype=np.float32)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        self.item_content_features = features / np.maximum(norms, 1e-12)

    def _initialise_embeddings(self) -> None:
        rng = np.random.default_rng(self.seed)
        scale = 1.0 / np.sqrt(self.embedding_dimension)
        self.user_embeddings = rng.normal(
            0.0, scale, size=(len(self.user_ids), self.embedding_dimension)
        ).astype(np.float32)
        self.item_embeddings = rng.normal(
            0.0, scale, size=(len(self.item_ids), self.embedding_dimension)
        ).astype(np.float32)

    def _build_histories(self, interactions: pd.DataFrame) -> None:
        latest = float(interactions["timestamp"].max()) if "timestamp" in interactions else 0.0
        for user_id, group in interactions.groupby("userId", sort=True):
            usable = group[group["movieId"].isin(self.item_to_index)].copy()
            indices = np.asarray(
                [self.item_to_index[int(item_id)] for item_id in usable["movieId"]],
                dtype=np.int64,
            )
            if "rating" in usable:
                weights = np.clip(usable["rating"].to_numpy(dtype=np.float32) / 5.0, 0.1, 1.0)
            else:
                weights = np.ones(len(usable), dtype=np.float32)
            if "timestamp" in usable and latest:
                age_days = (latest - usable["timestamp"].to_numpy(dtype=float)) / 86_400.0
                decay = np.exp(np.clip(-np.log(2.0) * np.maximum(age_days, 0.0) / 30.0, -20.0, 0.0))
                # Very old interactions remain weak but non-zero so the user
                # tower cannot become undefined on long historical datasets.
                weights *= np.maximum(decay, 1e-3)
            self.user_history_indices[int(user_id)] = indices
            self.user_history_weights[int(user_id)] = weights.astype(np.float32)

    def _encode_user_index(self, user_index: int) -> np.ndarray:
        user_vector = self.user_embeddings[user_index].copy()
        user_id = self.user_ids[user_index]
        history = self.user_history_indices.get(user_id)
        if history is not None and len(history):
            weights = self.user_history_weights[user_id]
            history_vector = np.average(self.item_embeddings[history], axis=0, weights=weights)
            user_vector += self.history_weight * history_vector
        return _normalise(user_vector)

    def _encode_unknown_user(self) -> np.ndarray:
        if not len(self.item_embeddings):
            return np.zeros(self.embedding_dimension, dtype=np.float32)
        return _normalise(np.mean(self.item_embeddings, axis=0))

    def _encode_item_index(self, item_index: int) -> np.ndarray:
        vector = self.item_embeddings[item_index].copy()
        vector += self.content_weight * self.item_content_features[item_index]
        return _normalise(vector)

    def _train(self, interactions: pd.DataFrame) -> None:
        rng = np.random.default_rng(self.seed)
        training_rows = interactions
        if "rating" in interactions:
            training_rows = interactions.loc[
                interactions["rating"] >= self.positive_rating_threshold
            ]
        pairs = [
            (self.user_to_index[int(row.userId)], self.item_to_index[int(row.movieId)])
            for row in training_rows[["userId", "movieId"]].itertuples(index=False)
            if int(row.movieId) in self.item_to_index
        ]
        histories = {
            user_index: set(indices.tolist())
            for user_index, indices in (
                (index, self.user_history_indices[user_id])
                for user_id, index in self.user_to_index.items()
            )
        }
        item_count = len(self.item_ids)
        for _ in range(self.epochs):
            total_loss = 0.0
            updates = 0
            for pair_index in rng.permutation(len(pairs)):
                user_index, positive_index = pairs[int(pair_index)]
                for _ in range(self.negative_samples):
                    negative_index = int(rng.integers(item_count))
                    attempts = 0
                    while negative_index in histories[user_index] and attempts < 20:
                        negative_index = int(rng.integers(item_count))
                        attempts += 1
                    if negative_index in histories[user_index]:
                        continue
                    user_vector = self._encode_user_index(user_index)
                    positive_vector = self._encode_item_index(positive_index)
                    negative_vector = self._encode_item_index(negative_index)
                    margin = float(user_vector @ (positive_vector - negative_vector))
                    coefficient = 1.0 / (1.0 + np.exp(np.clip(margin, -30.0, 30.0)))
                    difference = positive_vector - negative_vector
                    self.user_embeddings[user_index] += self.learning_rate * (
                        coefficient * difference
                        - self.regularization * self.user_embeddings[user_index]
                    )
                    self.item_embeddings[positive_index] += self.learning_rate * (
                        coefficient * user_vector
                        - self.regularization * self.item_embeddings[positive_index]
                    )
                    self.item_embeddings[negative_index] += self.learning_rate * (
                        -coefficient * user_vector
                        - self.regularization * self.item_embeddings[negative_index]
                    )
                    total_loss += float(np.logaddexp(0.0, -margin))
                    updates += 1
            self.training_loss.append(total_loss / max(updates, 1))

    def _rebuild_index(self) -> None:
        item_vectors = np.vstack(
            [self._encode_item_index(index) for index in range(len(self.item_ids))]
        )
        self.vector_index.fit(self.item_ids, item_vectors)

    def _user_vector(self, user_id: int) -> np.ndarray:
        index = self.user_to_index.get(int(user_id))
        return self._encode_user_index(index) if index is not None else self._encode_unknown_user()

    def retrieve(
        self, user_id: int, k: int = 10, exclude_item_ids: set[int] | None = None
    ) -> list[Recommendation]:
        """Retrieve candidates from the vector index and remove consumed items."""

        self._check_fitted()
        excluded = self._exclude_for_user(user_id, exclude_item_ids)
        requested = min(len(self.item_ids), max(k, self.candidate_k) + len(excluded))
        candidates = self.vector_index.query(self._user_vector(user_id), requested)
        recommendations = [
            Recommendation(item_id=item_id, score=score)
            for item_id, score in candidates
            if item_id not in excluded
        ]
        return recommendations[:k]

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        del context
        return self.retrieve(user_id, k, exclude_item_ids)

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        del context
        self._check_fitted()
        user_vector = self._user_vector(user_id)
        return {
            int(item_id): float(user_vector @ self._encode_item_index(self.item_to_index[item_id]))
            for item_id in item_ids
            if int(item_id) in self.item_to_index
        }

    def similar_items(self, item_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Return nearest item-tower vectors, excluding the query item."""

        self._check_fitted()
        index = self.item_to_index.get(int(item_id))
        if index is None:
            return []
        candidates = self.vector_index.query(
            self._encode_item_index(index), min(k + 1, len(self.item_ids))
        )
        return [
            (candidate_id, score) for candidate_id, score in candidates if candidate_id != item_id
        ][:k]

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        """Expose factual tower and index information for a recommendation."""

        score = self.score(user_id, [item_id]).get(int(item_id), 0.0)
        return {
            "model": self.model_name,
            "user_id": user_id,
            "item_id": item_id,
            "reason": "Retrieved because the user-tower and item-tower embeddings have high inner-product similarity.",
            "retrieval_score": score,
            "user_history_size": len(self.user_history.get(int(user_id), set())),
            "history_weight": self.history_weight,
            "content_weight": self.content_weight,
            "index_backend": self.vector_index.backend,
        }
