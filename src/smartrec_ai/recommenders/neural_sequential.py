"""Lightweight SASRec-inspired self-attention sequence recommender."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self

import numpy as np
import pandas as pd

from smartrec_ai.recommenders.base import BaseRecommender, Recommendation


class SASRecRecommender(BaseRecommender):
    """CPU-friendly single-head self-attention next-item model.

    This is a compact research implementation rather than a claim of a full
    Transformer stack: a causal suffix is encoded by learned query/key/value
    projections and item embeddings are updated with sampled pairwise loss.
    It preserves the essential SASRec idea—attention over an ordered item
    sequence—while remaining runnable without Torch or a GPU.
    """

    model_name = "sasrec_attention"

    def __init__(
        self,
        embedding_dimension: int = 16,
        max_history: int = 20,
        epochs: int = 2,
        negative_samples: int = 1,
        learning_rate: float = 0.02,
        regularization: float = 1e-4,
        max_training_examples: int = 20_000,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if min(embedding_dimension, max_history, epochs, negative_samples) < 1:
            raise ValueError("SASRec dimensions and training controls must be positive")
        self.embedding_dimension = embedding_dimension
        self.max_history = max_history
        self.epochs = epochs
        self.negative_samples = negative_samples
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.max_training_examples = max_training_examples
        self.seed = seed
        self.item_to_index: dict[int, int] = {}
        self.sequences: dict[int, list[int]] = {}
        self.sessions: dict[str, list[int]] = {}
        self.item_embeddings = np.empty((0, embedding_dimension), dtype=np.float32)
        self.query_projection = np.empty(
            (embedding_dimension, embedding_dimension), dtype=np.float32
        )
        self.key_projection = np.empty((embedding_dimension, embedding_dimension), dtype=np.float32)
        self.value_projection = np.empty(
            (embedding_dimension, embedding_dimension), dtype=np.float32
        )
        self.training_loss: list[float] = []

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame | None = None) -> Self:
        """Fit item representations on chronological next-item transitions."""

        del items
        required = {"userId", "movieId", "timestamp"}
        if required - set(interactions.columns):
            raise ValueError(f"SASRec requires columns: {sorted(required)}")
        self._set_common_state(interactions)
        self.item_ids = sorted(self.item_ids)
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.item_ids)}
        ordered = interactions.sort_values(["userId", "timestamp", "movieId"])
        self.sequences = {
            int(user_id): [int(item_id) for item_id in group["movieId"]]
            for user_id, group in ordered.groupby("userId", sort=True)
        }
        rng = np.random.default_rng(self.seed)
        scale = 1.0 / np.sqrt(self.embedding_dimension)
        self.item_embeddings = rng.normal(
            0.0, scale, (len(self.item_ids), self.embedding_dimension)
        ).astype(np.float32)
        self.query_projection = rng.normal(
            0.0, scale, (self.embedding_dimension, self.embedding_dimension)
        ).astype(np.float32)
        self.key_projection = rng.normal(
            0.0, scale, (self.embedding_dimension, self.embedding_dimension)
        ).astype(np.float32)
        self.value_projection = rng.normal(
            0.0, scale, (self.embedding_dimension, self.embedding_dimension)
        ).astype(np.float32)
        examples: list[tuple[list[int], int]] = []
        for sequence in self.sequences.values():
            for index in range(1, len(sequence)):
                examples.append(
                    (sequence[max(0, index - self.max_history) : index], sequence[index])
                )
        if len(examples) > self.max_training_examples:
            selected = rng.choice(len(examples), self.max_training_examples, replace=False)
            examples = [examples[int(index)] for index in np.sort(selected)]
        if not examples:
            raise ValueError("SASRec found no next-item training examples")
        known = set(self.item_ids)
        for _ in range(self.epochs):
            total_loss = 0.0
            updates = 0
            for history, target in (
                examples[int(index)] for index in rng.permutation(len(examples))
            ):
                context, _ = self._encode(history)
                target_index = self.item_to_index[target]
                positive = float(context @ self.item_embeddings[target_index])
                negative_id = int(rng.choice(list(known)))
                attempts = 0
                while negative_id in history and attempts < 20:
                    negative_id = int(rng.choice(list(known)))
                    attempts += 1
                negative_index = self.item_to_index[negative_id]
                negative = float(context @ self.item_embeddings[negative_index])
                margin = positive - negative
                coefficient = 1.0 / (1.0 + np.exp(np.clip(margin, -30.0, 30.0)))
                self.item_embeddings[target_index] += self.learning_rate * (
                    coefficient * context - self.regularization * self.item_embeddings[target_index]
                )
                self.item_embeddings[negative_index] += self.learning_rate * (
                    -coefficient * context
                    - self.regularization * self.item_embeddings[negative_index]
                )
                total_loss += float(np.logaddexp(0.0, -margin))
                updates += 1
            self.training_loss.append(total_loss / max(updates, 1))
        self.is_fitted = True
        return self

    def _encode(self, item_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        if not item_ids:
            return np.mean(self.item_embeddings, axis=0), np.empty(0, dtype=np.float32)
        indices = [
            self.item_to_index[item_id] for item_id in item_ids if item_id in self.item_to_index
        ]
        values = self.item_embeddings[indices]
        query = values[-1] @ self.query_projection
        keys = values @ self.key_projection
        projected_values = values @ self.value_projection
        logits = (keys @ query) / np.sqrt(self.embedding_dimension)
        logits -= np.max(logits)
        weights = np.exp(logits)
        weights /= max(float(weights.sum()), 1e-12)
        context = weights @ projected_values
        context /= max(float(np.linalg.norm(context)), 1e-12)
        return context.astype(np.float32), weights.astype(np.float32)

    def _history(self, user_id: int, context: Mapping[str, Any] | None) -> list[int]:
        values = dict(context or {})
        if "session_item_ids" in values:
            sequence = values["session_item_ids"]
        elif values.get("session_id") in self.sessions:
            sequence = self.sessions[str(values["session_id"])]
        else:
            sequence = self.sequences.get(int(user_id), [])
        return [int(item_id) for item_id in sequence if int(item_id) in self.item_to_index][
            -self.max_history :
        ]

    def register_session(self, session_id: str, item_ids: list[int] | None = None) -> list[int]:
        """Create a bounded live session for online next-item scoring."""

        self._check_fitted()
        values = [
            int(item_id) for item_id in (item_ids or []) if int(item_id) in self.item_to_index
        ]
        self.sessions[str(session_id)] = values[-self.max_history :]
        return list(self.sessions[str(session_id)])

    def update_session(self, session_id: str, item_id: int) -> list[int]:
        """Append an observed item to the live session state."""

        self._check_fitted()
        sequence = self.sessions.setdefault(str(session_id), [])
        if int(item_id) in self.item_to_index:
            sequence.append(int(item_id))
            del sequence[: -self.max_history]
        return list(sequence)

    def score(
        self,
        user_id: int,
        item_ids: list[int],
        context: Mapping[str, Any] | None = None,
    ) -> dict[int, float]:
        """Score candidates using attention-pooled sequence context."""

        self._check_fitted()
        history = self._history(user_id, context)
        encoded, _ = self._encode(history)
        return {
            int(item_id): float(encoded @ self.item_embeddings[self.item_to_index[int(item_id)]])
            for item_id in item_ids
            if int(item_id) in self.item_to_index
        }

    def recommend_session(
        self,
        session_id: str,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Return recommendations for a live session."""

        return self.recommend(
            -1, k, {**(context or {}), "session_id": session_id}, exclude_item_ids
        )

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        context: Mapping[str, Any] | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> list[Recommendation]:
        """Return unseen next-item recommendations."""

        self._check_fitted()
        scores = self.score(user_id, self.item_ids, context)
        excluded = set(exclude_item_ids or set())
        excluded.update(self._history(user_id, context))
        return self._rank_score_map(scores, user_id, k, excluded)

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        """Expose attention weights as grounded sequential evidence."""

        self._check_fitted()
        history = self._history(user_id, None)
        _, weights = self._encode(history)
        return {
            "model": self.model_name,
            "user_id": int(user_id),
            "item_id": int(item_id),
            "reason": "Recommended because the self-attention sequence encoder weighted the recent interaction history toward this next-item score.",
            "recent_sequence": history,
            "attention_weights": [float(value) for value in weights],
            "training_loss": list(self.training_loss),
        }
