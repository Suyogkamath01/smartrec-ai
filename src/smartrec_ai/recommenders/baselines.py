"""CPU-compatible popularity, neighbourhood, factorisation, BPR, and ALS models."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from smartrec_ai.recommenders.base import BaseRecommender, Recommendation


def _score_array(scores: np.ndarray, item_ids: list[int]) -> dict[int, float]:
    return {int(item_id): float(score) for item_id, score in zip(item_ids, scores, strict=True)}


class PopularityRecommender(BaseRecommender):
    """Global popularity baseline using interaction counts."""

    model_name = "popularity"

    def __init__(self) -> None:
        super().__init__()
        self.item_scores: dict[int, float] = {}

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        self._set_common_state(interactions)
        counts = interactions.groupby("movieId").size().astype(float)
        self.item_scores = {int(item_id): float(score) for item_id, score in counts.items()}
        self.is_fitted = True
        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        return self._rank_score_map(self.item_scores, user_id, k, exclude_item_ids)

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        self._check_fitted()
        return {int(item_id): self.item_scores.get(int(item_id), 0.0) for item_id in item_ids}


class TrendingRecommender(PopularityRecommender):
    """Exponentially recency-weighted popularity baseline."""

    model_name = "trending"

    def __init__(self, half_life_days: float = 30.0) -> None:
        super().__init__()
        self.half_life_days = half_life_days

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        if "timestamp" not in interactions:
            raise ValueError("Trending recommender requires a timestamp column")
        self._set_common_state(interactions)
        latest = float(interactions["timestamp"].max())
        age_days = (latest - interactions["timestamp"].astype(float)) / 86_400.0
        weights = np.exp(-np.log(2.0) * age_days / self.half_life_days)
        weighted = interactions.assign(_weight=weights).groupby("movieId")["_weight"].sum()
        self.item_scores = {int(item_id): float(score) for item_id, score in weighted.items()}
        self.is_fitted = True
        return self


class RandomRecommender(BaseRecommender):
    """Deterministic random baseline with user-item-specific pseudo-scores."""

    model_name = "random"

    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        self.seed = seed

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        self._set_common_state(interactions)
        self.is_fitted = True
        return self

    def _pseudo_score(self, user_id: int, item_id: int) -> float:
        value = (int(user_id) * 1_000_003 + int(item_id) * 97 + self.seed) % 2_147_483_647
        return float(value) / 2_147_483_647.0

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        scores = {item_id: self._pseudo_score(user_id, item_id) for item_id in self.item_ids}
        return self._rank_score_map(scores, user_id, k, exclude_item_ids)

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        self._check_fitted()
        return {item_id: self._pseudo_score(user_id, item_id) for item_id in item_ids}


class CategoryPopularityRecommender(PopularityRecommender):
    """Popularity baseline adjusted toward a user's historically preferred genres."""

    model_name = "category_popularity"

    def __init__(self) -> None:
        super().__init__()
        self.item_genres: dict[int, set[str]] = {}
        self.genre_scores: dict[str, float] = {}

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        if items is None or not {"movieId", "genres"}.issubset(items.columns):
            raise ValueError("Category popularity requires movieId and genres metadata")
        super().fit(interactions, items)
        self.item_genres = {
            int(row.movieId): set(str(row.genres).split("|")) - {"(no genres listed)"}
            for row in items[["movieId", "genres"]].itertuples(index=False)
        }
        self.genre_scores = defaultdict(float)
        for item_id, score in self.item_scores.items():
            for genre in self.item_genres.get(item_id, set()):
                self.genre_scores[genre] += score
        return self

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        history = self.user_history.get(int(user_id), set())
        preferred = Counter(
            genre for item_id in history for genre in self.item_genres.get(item_id, set())
        )
        total = max(sum(preferred.values()), 1)
        scores = {
            item_id: base_score * (1.0 + sum(preferred[genre] / total for genre in genres))
            for item_id, base_score in self.item_scores.items()
            for genres in [self.item_genres.get(item_id, set())]
        }
        return self._rank_score_map(scores, user_id, k, exclude_item_ids)


class _SparseCollaborativeRecommender(BaseRecommender):
    """Shared sparse matrix construction for user/item neighbourhood models."""

    def __init__(self, n_neighbors: int = 20) -> None:
        super().__init__()
        self.n_neighbors = n_neighbors
        self.user_to_index: dict[int, int] = {}
        self.item_to_index: dict[int, int] = {}
        self.index_to_user: list[int] = []
        self.index_to_item: list[int] = []
        self.matrix = csr_matrix((0, 0), dtype=np.float32)

    def _build_matrix(self, interactions: pd.DataFrame) -> None:
        self._set_common_state(interactions)
        self.index_to_user = sorted(int(user_id) for user_id in interactions["userId"].unique())
        self.index_to_item = sorted(int(item_id) for item_id in interactions["movieId"].unique())
        self.user_to_index = {user_id: index for index, user_id in enumerate(self.index_to_user)}
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.index_to_item)}
        rows = interactions["userId"].map(self.user_to_index).to_numpy()
        columns = interactions["movieId"].map(self.item_to_index).to_numpy()
        values = (
            interactions["rating"].to_numpy(dtype=np.float32)
            if "rating" in interactions
            else np.ones(len(interactions), dtype=np.float32)
        )
        self.matrix = csr_matrix(
            (values, (rows, columns)),
            shape=(len(self.index_to_user), len(self.index_to_item)),
            dtype=np.float32,
        )

    def _user_index(self, user_id: int) -> int | None:
        return self.user_to_index.get(int(user_id))


class UserUserCFRecommender(_SparseCollaborativeRecommender):
    """User-user cosine neighbourhood collaborative filtering."""

    model_name = "user_user_cf"

    def __init__(self, n_neighbors: int = 20) -> None:
        super().__init__(n_neighbors)
        self.neighbors: NearestNeighbors | None = None

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        self._build_matrix(interactions)
        n_neighbors = min(self.n_neighbors + 1, max(self.matrix.shape[0], 1))
        self.neighbors = NearestNeighbors(
            n_neighbors=n_neighbors, metric="cosine", algorithm="brute"
        )
        self.neighbors.fit(self.matrix)
        self.is_fitted = True
        return self

    def _all_scores(self, user_id: int) -> np.ndarray:
        index = self._user_index(user_id)
        if index is None or self.neighbors is None:
            return np.zeros(len(self.index_to_item), dtype=np.float32)
        distances, indices = self.neighbors.kneighbors(self.matrix[index])
        similarities = np.maximum(1.0 - distances[0], 0.0)
        similarities[indices[0] == index] = 0.0
        return np.asarray(
            similarities @ self.matrix[indices[0]].toarray(), dtype=np.float32
        ).ravel()

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        return self._rank_score_map(
            _score_array(self._all_scores(user_id), self.index_to_item),
            user_id,
            k,
            exclude_item_ids,
        )

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        scores = _score_array(self._all_scores(user_id), self.index_to_item)
        return {item_id: scores.get(item_id, 0.0) for item_id in item_ids}


class ItemItemCFRecommender(_SparseCollaborativeRecommender):
    """Item-item cosine neighbourhood collaborative filtering."""

    model_name = "item_item_cf"

    def __init__(self, n_neighbors: int = 20) -> None:
        super().__init__(n_neighbors)
        self.item_similarity: csr_matrix | None = None

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        self._build_matrix(interactions)
        item_matrix = self.matrix.T.tocsr()
        n_neighbors = min(self.n_neighbors + 1, max(item_matrix.shape[0], 1))
        neighbors = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine", algorithm="brute")
        neighbors.fit(item_matrix)
        distances, indices = neighbors.kneighbors(item_matrix)
        similarities = np.maximum(1.0 - distances, 0.0)
        similarities[indices == np.arange(len(self.index_to_item))[:, None]] = 0.0
        rows = np.repeat(np.arange(len(self.index_to_item)), n_neighbors)
        self.item_similarity = csr_matrix(
            (similarities.ravel(), (rows, indices.ravel())),
            shape=(len(self.index_to_item), len(self.index_to_item)),
        )
        self.is_fitted = True
        return self

    def _all_scores(self, user_id: int) -> np.ndarray:
        index = self._user_index(user_id)
        if index is None or self.item_similarity is None:
            return np.zeros(len(self.index_to_item), dtype=np.float32)
        return np.asarray(self.matrix[index].dot(self.item_similarity).toarray()).ravel()

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        return self._rank_score_map(
            _score_array(self._all_scores(user_id), self.index_to_item),
            user_id,
            k,
            exclude_item_ids,
        )

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        scores = _score_array(self._all_scores(user_id), self.index_to_item)
        return {item_id: scores.get(item_id, 0.0) for item_id in item_ids}


class MatrixFactorizationRecommender(_SparseCollaborativeRecommender):
    """Truncated-SVD matrix factorisation baseline over a sparse rating matrix."""

    model_name = "matrix_factorization"

    def __init__(self, factors: int = 32, seed: int = 42) -> None:
        super().__init__()
        self.factors = factors
        self.seed = seed
        self.user_factors = np.empty((0, 0), dtype=np.float32)
        self.item_factors = np.empty((0, 0), dtype=np.float32)

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        self._build_matrix(interactions)
        components = max(1, min(self.factors, min(self.matrix.shape) - 1))
        svd = TruncatedSVD(n_components=components, random_state=self.seed)
        self.user_factors = svd.fit_transform(self.matrix).astype(np.float32)
        self.item_factors = svd.components_.T.astype(np.float32)
        self.is_fitted = True
        return self

    def _all_scores(self, user_id: int) -> np.ndarray:
        index = self._user_index(user_id)
        if index is None or self.item_factors.size == 0:
            return np.zeros(len(self.index_to_item), dtype=np.float32)
        return self.user_factors[index] @ self.item_factors.T

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        return self._rank_score_map(
            _score_array(self._all_scores(user_id), self.index_to_item),
            user_id,
            k,
            exclude_item_ids,
        )

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        scores = _score_array(self._all_scores(user_id), self.index_to_item)
        return {item_id: scores.get(item_id, 0.0) for item_id in item_ids}


class BPRRecommender(_SparseCollaborativeRecommender):
    """Bayesian Personalised Ranking with deterministic negative sampling."""

    model_name = "bpr"

    def __init__(
        self,
        factors: int = 32,
        epochs: int = 5,
        learning_rate: float = 0.03,
        regularization: float = 0.002,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.factors = factors
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.seed = seed
        self.user_factors = np.empty((0, 0), dtype=np.float32)
        self.item_factors = np.empty((0, 0), dtype=np.float32)

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        self._build_matrix(interactions)
        rng = np.random.default_rng(self.seed)
        n_users, n_items = self.matrix.shape
        self.user_factors = rng.normal(0.0, 0.05, size=(n_users, self.factors)).astype(np.float32)
        self.item_factors = rng.normal(0.0, 0.05, size=(n_items, self.factors)).astype(np.float32)
        positive_sets = [set(row.indices) for row in self.matrix]
        active_users = [index for index, values in enumerate(positive_sets) if values]
        for _ in range(self.epochs):
            for user_index in rng.permutation(active_users):
                positives = positive_sets[user_index]
                positive_index = int(rng.choice(list(positives)))
                negative_index = int(rng.integers(n_items))
                attempts = 0
                while negative_index in positives and attempts < 20:
                    negative_index = int(rng.integers(n_items))
                    attempts += 1
                if negative_index in positives:
                    continue
                user_vector = self.user_factors[user_index]
                positive_vector = self.item_factors[positive_index]
                negative_vector = self.item_factors[negative_index]
                difference = positive_vector - negative_vector
                margin = float(user_vector @ difference)
                sigmoid = 1.0 / (1.0 + np.exp(np.clip(margin, -30.0, 30.0)))
                self.user_factors[user_index] += self.learning_rate * (
                    sigmoid * difference - self.regularization * user_vector
                )
                self.item_factors[positive_index] += self.learning_rate * (
                    sigmoid * user_vector - self.regularization * positive_vector
                )
                self.item_factors[negative_index] += self.learning_rate * (
                    -sigmoid * user_vector - self.regularization * negative_vector
                )
        self.is_fitted = True
        return self

    def _all_scores(self, user_id: int) -> np.ndarray:
        index = self._user_index(user_id)
        if index is None or self.item_factors.size == 0:
            return np.zeros(len(self.index_to_item), dtype=np.float32)
        return self.user_factors[index] @ self.item_factors.T

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        return self._rank_score_map(
            _score_array(self._all_scores(user_id), self.index_to_item),
            user_id,
            k,
            exclude_item_ids,
        )

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        scores = _score_array(self._all_scores(user_id), self.index_to_item)
        return {item_id: scores.get(item_id, 0.0) for item_id in item_ids}


class ALSRecommender(_SparseCollaborativeRecommender):
    """Implicit-feedback alternating least squares for bounded CPU datasets."""

    model_name = "als"

    def __init__(
        self,
        factors: int = 32,
        iterations: int = 5,
        alpha: float = 15.0,
        regularization: float = 0.1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.factors = factors
        self.iterations = iterations
        self.alpha = alpha
        self.regularization = regularization
        self.seed = seed
        self.user_factors = np.empty((0, 0), dtype=np.float32)
        self.item_factors = np.empty((0, 0), dtype=np.float32)

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        self._build_matrix(interactions)
        rng = np.random.default_rng(self.seed)
        n_users, n_items = self.matrix.shape
        self.user_factors = rng.normal(0.0, 0.05, size=(n_users, self.factors)).astype(np.float32)
        self.item_factors = rng.normal(0.0, 0.05, size=(n_items, self.factors)).astype(np.float32)
        identity = np.eye(self.factors, dtype=np.float32)
        for _ in range(self.iterations):
            self.user_factors = self._solve_side(self.matrix, self.item_factors, identity)
            self.item_factors = self._solve_side(self.matrix.T.tocsr(), self.user_factors, identity)
        self.is_fitted = True
        return self

    def _solve_side(
        self,
        interactions: csr_matrix,
        other_factors: np.ndarray,
        identity: np.ndarray,
    ) -> np.ndarray:
        gram = other_factors.T @ other_factors
        factors = np.zeros((interactions.shape[0], self.factors), dtype=np.float32)
        for row_index in range(interactions.shape[0]):
            row = interactions.getrow(row_index)
            indices = row.indices
            if len(indices) == 0:
                continue
            observed = np.asarray(row.data, dtype=np.float32)
            confidence = 1.0 + self.alpha * np.maximum(observed, 0.1)
            selected = other_factors[indices]
            system = gram + (selected.T * (confidence - 1.0)) @ selected
            system += self.regularization * identity
            target = (selected.T * confidence) @ np.ones(len(indices), dtype=np.float32)
            factors[row_index] = np.linalg.solve(system, target)
        return factors

    def _all_scores(self, user_id: int) -> np.ndarray:
        index = self._user_index(user_id)
        if index is None or self.item_factors.size == 0:
            return np.zeros(len(self.index_to_item), dtype=np.float32)
        return self.user_factors[index] @ self.item_factors.T

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        return self._rank_score_map(
            _score_array(self._all_scores(user_id), self.index_to_item),
            user_id,
            k,
            exclude_item_ids,
        )

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        scores = _score_array(self._all_scores(user_id), self.index_to_item)
        return {item_id: scores.get(item_id, 0.0) for item_id in item_ids}
