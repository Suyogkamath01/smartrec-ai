"""Pairwise learning-to-rank backends and ranked recommendation wrapper."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from smartrec_ai.ranking.features import RankingFeatureBuilder
from smartrec_ai.recommenders.base import BaseRecommender, Recommendation


class PairwiseLinearRanker:
    """Dependency-light pairwise logistic ranker for CPU reproducibility."""

    def __init__(
        self,
        epochs: int = 15,
        pairs_per_group: int = 50,
        learning_rate: float = 0.03,
        regularization: float = 1e-3,
        seed: int = 42,
    ) -> None:
        self.epochs = epochs
        self.pairs_per_group = pairs_per_group
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.seed = seed
        self.mean = np.empty(0, dtype=np.float32)
        self.scale = np.empty(0, dtype=np.float32)
        self.weights = np.empty(0, dtype=np.float32)
        self.feature_names: list[str] = []
        self.training_loss: list[float] = []
        self.is_fitted = False

    def fit(
        self,
        features: pd.DataFrame,
        labels: np.ndarray,
        groups: np.ndarray,
    ) -> PairwiseLinearRanker:
        """Fit on grouped candidate rows with binary relevance labels."""

        if len(features) != len(labels) or len(labels) != len(groups):
            raise ValueError("Features, labels, and groups must have equal length")
        if not np.any(labels > 0) or not np.any(labels <= 0):
            raise ValueError("Pairwise ranking needs both positive and negative candidates")
        self.feature_names = list(features.columns)
        matrix = features.to_numpy(dtype=np.float32)
        self.mean = matrix.mean(axis=0)
        self.scale = matrix.std(axis=0)
        self.scale = np.maximum(self.scale, 1e-6)
        scaled = (matrix - self.mean) / self.scale
        self.weights = np.zeros(matrix.shape[1], dtype=np.float32)
        rng = np.random.default_rng(self.seed)
        group_values = np.unique(groups)
        for _ in range(self.epochs):
            order = rng.permutation(group_values)
            loss = 0.0
            pair_count = 0
            for group in order:
                indices = np.flatnonzero(groups == group)
                positives = indices[labels[indices] > 0]
                negatives = indices[labels[indices] <= 0]
                if not len(positives) or not len(negatives):
                    continue
                pair_total = min(self.pairs_per_group, len(positives) * len(negatives))
                for _ in range(pair_total):
                    positive = int(rng.choice(positives))
                    negative = int(rng.choice(negatives))
                    difference = scaled[positive] - scaled[negative]
                    margin = float(self.weights @ difference)
                    coefficient = 1.0 / (1.0 + np.exp(np.clip(margin, -30.0, 30.0)))
                    self.weights += self.learning_rate * (
                        coefficient * difference - self.regularization * self.weights
                    )
                    loss += float(np.logaddexp(0.0, -margin))
                    pair_count += 1
            self.training_loss.append(loss / max(pair_count, 1))
        self.is_fitted = True
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("PairwiseLinearRanker must be fitted before predict")
        matrix = features[self.feature_names].to_numpy(dtype=np.float32)
        return ((matrix - self.mean) / self.scale) @ self.weights

    def feature_importances(self) -> dict[str, float]:
        values = np.abs(self.weights)
        total = float(values.sum())
        if total == 0:
            return {name: 0.0 for name in self.feature_names}
        return {
            name: float(value / total)
            for name, value in zip(self.feature_names, values, strict=True)
        }


class LightGBMRankerAdapter:
    """Optional LightGBM LambdaMART backend with the same ranker contract."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.model: Any = None
        self.feature_names: list[str] = []
        self.is_fitted = False

    def fit(
        self, features: pd.DataFrame, labels: np.ndarray, groups: np.ndarray
    ) -> LightGBMRankerAdapter:
        try:
            from lightgbm import LGBMRanker  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("LightGBM is not installed") from exc
        self.feature_names = list(features.columns)
        group_sizes = [int(np.sum(groups == group)) for group in np.unique(groups)]
        self.model = LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=10,
            random_state=self.seed,
            verbosity=-1,
        )
        self.model.fit(features, labels, group=group_sizes)
        self.is_fitted = True
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted or self.model is None:
            raise RuntimeError("LightGBM ranker must be fitted before predict")
        return np.asarray(self.model.predict(features[self.feature_names]), dtype=np.float32)

    def feature_importances(self) -> dict[str, float]:
        if self.model is None:
            return {name: 0.0 for name in self.feature_names}
        values = np.asarray(self.model.feature_importances_, dtype=float)
        total = float(values.sum())
        if total == 0:
            return {name: 0.0 for name in self.feature_names}
        return {
            name: float(value / total)
            for name, value in zip(self.feature_names, values, strict=True)
        }


class LearningToRankRecommender(BaseRecommender):
    """Two-stage recommender that reranks retrieved candidates."""

    model_name = "learning_to_rank"

    def __init__(
        self,
        candidate_generator: BaseRecommender,
        feature_builder: RankingFeatureBuilder,
        requested_backend: str = "lightgbm",
        top_k: int = 10,
        candidate_k: int = 50,
        epochs: int = 15,
        pairs_per_group: int = 50,
        learning_rate: float = 0.03,
        regularization: float = 1e-3,
        retrieval_prior_weight: float = 0.35,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.candidate_generator = candidate_generator
        self.feature_builder = feature_builder
        self.requested_backend = requested_backend
        self.actual_backend = "unfitted"
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.epochs = epochs
        self.pairs_per_group = pairs_per_group
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.retrieval_prior_weight = retrieval_prior_weight
        self.seed = seed
        self.ranker: PairwiseLinearRanker | LightGBMRankerAdapter | None = None
        self.training_rows = 0
        self.training_groups = 0
        self.training_positive_rate = 0.0

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        if items is None:
            raise ValueError("Learning-to-rank requires item metadata")
        self.candidate_generator.fit(interactions, items)
        self._set_common_state(interactions)
        self.item_ids = list(self.candidate_generator.item_ids)
        self.feature_builder.fit(interactions, items)
        self.is_fitted = True
        return self

    def fit_ranker(
        self,
        labels_interactions: pd.DataFrame,
        relevance_threshold: float = 4.0,
    ) -> dict[str, Any]:
        """Fit the ranker on future validation labels from retrieved candidates."""

        self._check_fitted()
        positive_items = {
            int(user_id): set(
                int(item_id)
                for item_id in group.loc[group["rating"] >= relevance_threshold, "movieId"]
            )
            for user_id, group in labels_interactions.groupby("userId")
        }
        feature_frames: list[pd.DataFrame] = []
        labels: list[int] = []
        groups: list[int] = []
        for user_id in sorted(positive_items):
            retrieved = self.candidate_generator.recommend(user_id, k=self.candidate_k)
            if not retrieved:
                continue
            candidate_ids = [recommendation.item_id for recommendation in retrieved]
            retrieval_scores = {
                recommendation.item_id: recommendation.score for recommendation in retrieved
            }
            frame = self.feature_builder.transform(user_id, candidate_ids, retrieval_scores)
            target = [int(item_id in positive_items[user_id]) for item_id in candidate_ids]
            if not any(target) or all(target):
                continue
            feature_frames.append(frame)
            labels.extend(target)
            groups.extend([int(user_id)] * len(target))
        if not feature_frames:
            raise ValueError("No candidate groups contained both positive and negative labels")
        features = pd.concat(feature_frames, ignore_index=True)
        label_array = np.asarray(labels, dtype=np.int8)
        group_array = np.asarray(groups, dtype=np.int64)
        self.ranker = self._build_ranker()
        self.ranker.fit(features, label_array, group_array)
        self.actual_backend = (
            "lightgbm" if isinstance(self.ranker, LightGBMRankerAdapter) else "pairwise_linear"
        )
        self.model_name = f"ltr_{self.actual_backend}"
        self.training_rows = len(features)
        self.training_groups = len(np.unique(group_array))
        self.training_positive_rate = float(label_array.mean())
        return {
            "rows": self.training_rows,
            "groups": self.training_groups,
            "positive_rate": self.training_positive_rate,
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "feature_names": list(features.columns),
            "feature_importances": self.feature_importances(),
            "training_loss": getattr(self.ranker, "training_loss", []),
        }

    def _build_ranker(self) -> PairwiseLinearRanker | LightGBMRankerAdapter:
        if self.requested_backend == "lightgbm":
            try:
                ranker = LightGBMRankerAdapter(seed=self.seed)
                # Defer no-op: fitting below confirms the optional dependency.
                import lightgbm  # type: ignore[import-not-found]  # noqa: F401
            except ImportError:
                pass
            else:
                return ranker
        return PairwiseLinearRanker(
            epochs=self.epochs,
            pairs_per_group=self.pairs_per_group,
            learning_rate=self.learning_rate,
            regularization=self.regularization,
            seed=self.seed,
        )

    def _candidate_features(
        self,
        user_id: int,
        candidate_ids: list[int],
        retrieval_scores: Mapping[int, float],
        context: Mapping[str, Any] | None,
    ) -> pd.DataFrame:
        if self.ranker is None:
            raise RuntimeError("Learning-to-rank model must be fitted before recommendation")
        return self.feature_builder.transform(user_id, candidate_ids, retrieval_scores, context)

    @staticmethod
    def _minmax(values: np.ndarray) -> np.ndarray:
        minimum = float(values.min()) if len(values) else 0.0
        maximum = float(values.max()) if len(values) else 0.0
        if maximum <= minimum:
            return np.full(len(values), 0.5, dtype=np.float32)
        return (values - minimum) / (maximum - minimum)

    def _final_scores(self, learned: np.ndarray, retrieval: np.ndarray) -> np.ndarray:
        """Blend learned ranking scores with a bounded retrieval prior."""

        learned_norm = self._minmax(np.asarray(learned, dtype=np.float32))
        retrieval_norm = self._minmax(np.asarray(retrieval, dtype=np.float32))
        return (1.0 - self.retrieval_prior_weight) * learned_norm + (
            self.retrieval_prior_weight * retrieval_norm
        )

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        self._check_fitted()
        retrieved = self.candidate_generator.recommend(
            user_id, k=max(self.candidate_k, k), context=context, exclude_item_ids=exclude_item_ids
        )
        if not retrieved:
            return []
        candidate_ids = [recommendation.item_id for recommendation in retrieved]
        retrieval_scores = {
            recommendation.item_id: recommendation.score for recommendation in retrieved
        }
        features = self._candidate_features(user_id, candidate_ids, retrieval_scores, context)
        learned_scores = (
            self.ranker.predict(features) if self.ranker is not None else np.zeros(len(features))
        )
        scores = self._final_scores(
            learned_scores,
            np.asarray([retrieval_scores[item_id] for item_id in candidate_ids], dtype=np.float32),
        )
        ranked = sorted(
            (
                Recommendation(item_id=item_id, score=float(score))
                for item_id, score in zip(candidate_ids, scores, strict=True)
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
        self._check_fitted()
        retrieval_scores = self.candidate_generator.score(user_id, item_ids, context)
        candidate_ids = [int(item_id) for item_id in item_ids if int(item_id) in retrieval_scores]
        if not candidate_ids:
            return {}
        features = self._candidate_features(user_id, candidate_ids, retrieval_scores, context)
        learned_scores = (
            self.ranker.predict(features) if self.ranker is not None else np.zeros(len(features))
        )
        scores = self._final_scores(
            learned_scores,
            np.asarray([retrieval_scores[item_id] for item_id in candidate_ids], dtype=np.float32),
        )
        return {item_id: float(score) for item_id, score in zip(candidate_ids, scores, strict=True)}

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        self._check_fitted()
        score = self.score(user_id, [item_id]).get(int(item_id), 0.0)
        importances = self.feature_importances()
        return {
            "model": self.model_name,
            "user_id": user_id,
            "item_id": item_id,
            "rank_score": score,
            "requested_backend": self.requested_backend,
            "actual_backend": self.actual_backend,
            "retrieval_prior_weight": self.retrieval_prior_weight,
            "top_features": sorted(importances.items(), key=lambda pair: (-pair[1], pair[0]))[:5],
        }

    def feature_importances(self) -> dict[str, float]:
        if self.ranker is None:
            return {name: 0.0 for name in self.feature_builder.feature_names}
        return self.ranker.feature_importances()
