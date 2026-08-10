"""CPU-compatible neural collaborative filtering with an MLP interaction head."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from smartrec_ai.recommenders.base import BaseRecommender, Recommendation


def _sigmoid(value: float) -> float:
    """Numerically stable scalar sigmoid."""

    clipped = float(np.clip(value, -30.0, 30.0))
    return 1.0 / (1.0 + float(np.exp(-clipped)))


class NeuralCFRecommender(BaseRecommender):
    """Neural CF model trained with sampled implicit-feedback BCE updates.

    The implementation intentionally uses NumPy rather than requiring Torch so
    the research path remains runnable in the CPU demo. It learns user/item
    embeddings, a ReLU interaction MLP, and an output logit; unknown users use
    the mean learned user representation as a deterministic cold-start prior.
    """

    model_name = "neural_cf_mlp"

    def __init__(
        self,
        embedding_dimension: int = 16,
        hidden_dimension: int = 32,
        epochs: int = 2,
        negative_samples: int = 1,
        learning_rate: float = 0.02,
        regularization: float = 1e-4,
        positive_rating_threshold: float = 4.0,
        max_training_examples: int = 20_000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if min(embedding_dimension, hidden_dimension, epochs, negative_samples) < 1:
            raise ValueError("Neural CF dimensions and training controls must be positive")
        if learning_rate <= 0 or regularization < 0 or max_training_examples < 1:
            raise ValueError("Neural CF optimisation controls are invalid")
        self.embedding_dimension = embedding_dimension
        self.hidden_dimension = hidden_dimension
        self.epochs = epochs
        self.negative_samples = negative_samples
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.positive_rating_threshold = positive_rating_threshold
        self.max_training_examples = max_training_examples
        self.seed = seed
        self.user_ids: list[int] = []
        self.user_to_index: dict[int, int] = {}
        self.item_to_index: dict[int, int] = {}
        self.user_embeddings = np.empty((0, embedding_dimension), dtype=np.float32)
        self.item_embeddings = np.empty((0, embedding_dimension), dtype=np.float32)
        self.hidden_weights = np.empty(
            (embedding_dimension * 2, hidden_dimension), dtype=np.float32
        )
        self.hidden_bias = np.zeros(hidden_dimension, dtype=np.float32)
        self.output_weights = np.empty(hidden_dimension, dtype=np.float32)
        self.output_bias = 0.0
        self.training_loss: list[float] = []

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        """Fit the MLP on positive interactions and deterministic negatives."""

        del items
        self._set_common_state(interactions)
        self.user_ids = sorted(int(value) for value in interactions["userId"].unique())
        self.user_to_index = {value: index for index, value in enumerate(self.user_ids)}
        self.item_ids = sorted(int(value) for value in self.item_ids)
        self.item_to_index = {value: index for index, value in enumerate(self.item_ids)}
        if not self.user_ids or not self.item_ids:
            raise ValueError("Neural CF requires at least one user and one item")
        rng = np.random.default_rng(self.seed)
        scale = 1.0 / np.sqrt(self.embedding_dimension)
        self.user_embeddings = rng.normal(
            0.0, scale, (len(self.user_ids), self.embedding_dimension)
        ).astype(np.float32)
        self.item_embeddings = rng.normal(
            0.0, scale, (len(self.item_ids), self.embedding_dimension)
        ).astype(np.float32)
        self.hidden_weights = rng.normal(
            0.0,
            1.0 / np.sqrt(self.embedding_dimension * 2),
            (self.embedding_dimension * 2, self.hidden_dimension),
        ).astype(np.float32)
        self.hidden_bias = np.zeros(self.hidden_dimension, dtype=np.float32)
        self.output_weights = rng.normal(
            0.0, 1.0 / np.sqrt(self.hidden_dimension), self.hidden_dimension
        ).astype(np.float32)
        self.output_bias = 0.0

        positive = interactions
        if "rating" in interactions:
            positive = interactions.loc[interactions["rating"] >= self.positive_rating_threshold]
        pairs = [
            (self.user_to_index[int(row.userId)], self.item_to_index[int(row.movieId)])
            for row in positive[["userId", "movieId"]].itertuples(index=False)
            if int(row.userId) in self.user_to_index and int(row.movieId) in self.item_to_index
        ]
        if not pairs:
            raise ValueError("Neural CF found no positive training interactions")
        if len(pairs) > self.max_training_examples:
            selected = rng.choice(len(pairs), self.max_training_examples, replace=False)
            pairs = [pairs[int(index)] for index in np.sort(selected)]
        histories = {
            self.user_to_index[user_id]: set(self.user_history.get(user_id, set()))
            for user_id in self.user_ids
        }
        for _ in range(self.epochs):
            total_loss = 0.0
            updates = 0
            for pair_index in rng.permutation(len(pairs)):
                user_index, positive_index = pairs[int(pair_index)]
                total_loss += self._update(user_index, positive_index, 1.0)
                updates += 1
                for _ in range(self.negative_samples):
                    negative_index = int(rng.integers(len(self.item_ids)))
                    attempts = 0
                    while self.item_ids[negative_index] in histories[user_index] and attempts < 20:
                        negative_index = int(rng.integers(len(self.item_ids)))
                        attempts += 1
                    if self.item_ids[negative_index] in histories[user_index]:
                        continue
                    total_loss += self._update(user_index, negative_index, 0.0)
                    updates += 1
            self.training_loss.append(total_loss / max(updates, 1))
        self.is_fitted = True
        return self

    def _forward(self, user_index: int, item_index: int) -> tuple[float, np.ndarray, np.ndarray]:
        return self._forward_vectors(self.user_embeddings[user_index], item_index)

    def _forward_vectors(
        self, user_vector: np.ndarray, item_index: int
    ) -> tuple[float, np.ndarray, np.ndarray]:
        features = np.concatenate([user_vector, self.item_embeddings[item_index]])
        hidden_pre = features @ self.hidden_weights + self.hidden_bias
        hidden = np.maximum(hidden_pre, 0.0)
        probability = _sigmoid(float(hidden @ self.output_weights + self.output_bias))
        return probability, features, hidden_pre

    def _update(self, user_index: int, item_index: int, label: float) -> float:
        probability, features, hidden_pre = self._forward(user_index, item_index)
        error = probability - label
        hidden = np.maximum(hidden_pre, 0.0)
        gradient_output = error * hidden
        gradient_hidden_bias = error * self.output_weights * (hidden_pre > 0)
        gradient_weights = np.outer(features, gradient_hidden_bias)
        gradient_features = gradient_hidden_bias @ self.hidden_weights.T
        step = self.learning_rate
        self.output_weights -= step * (gradient_output + self.regularization * self.output_weights)
        self.output_bias -= step * error
        self.hidden_weights -= step * (gradient_weights + self.regularization * self.hidden_weights)
        self.hidden_bias -= step * gradient_hidden_bias
        self.user_embeddings[user_index] -= step * (
            gradient_features[: self.embedding_dimension]
            + self.regularization * self.user_embeddings[user_index]
        )
        self.item_embeddings[item_index] -= step * (
            gradient_features[self.embedding_dimension :]
            + self.regularization * self.item_embeddings[item_index]
        )
        return float(
            -(
                label * np.log(max(probability, 1e-8))
                + (1.0 - label) * np.log(max(1.0 - probability, 1e-8))
            )
        )

    def _user_index(self, user_id: int) -> int | None:
        return self.user_to_index.get(int(user_id))

    def _score_pair(self, user_id: int, item_id: int) -> float:
        item_index = self.item_to_index.get(int(item_id))
        if item_index is None:
            return 0.0
        user_index = self._user_index(user_id)
        if user_index is None:
            user_vector = np.mean(self.user_embeddings, axis=0)
            return self._forward_vectors(user_vector, item_index)[0]
        return self._forward(user_index, item_index)[0]

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        """Score candidates with the learned neural interaction function."""

        del context
        self._check_fitted()
        return {int(item_id): self._score_pair(user_id, int(item_id)) for item_id in item_ids}

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Return top unseen items under the MLP score."""

        del context
        self._check_fitted()
        scores = self.score(user_id, self.item_ids)
        return self._rank_score_map(scores, user_id, k, exclude_item_ids)

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        """Expose the learned neural score and interaction dimensions."""

        self._check_fitted()
        return {
            "model": self.model_name,
            "user_id": int(user_id),
            "item_id": int(item_id),
            "reason": "Recommended because the neural user-item MLP assigned a high interaction probability.",
            "interaction_probability": self._score_pair(user_id, item_id),
            "embedding_dimension": self.embedding_dimension,
            "hidden_dimension": self.hidden_dimension,
            "training_loss": list(self.training_loss),
            "cold_start_user": self._user_index(user_id) is None,
        }
