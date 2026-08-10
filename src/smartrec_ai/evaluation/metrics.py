"""Recommendation metrics independent of any model implementation."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def precision_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Fraction of the top-k list that is relevant."""

    top_k = list(recommended)[:k]
    return sum(item_id in relevant for item_id in top_k) / max(k, 1)


def recall_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Fraction of relevant test items recovered in the top-k list."""

    top_k = list(recommended)[:k]
    return sum(item_id in relevant for item_id in top_k) / max(len(relevant), 1)


def hit_rate_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Whether at least one relevant item appears in the top-k list."""

    return float(any(item_id in relevant for item_id in list(recommended)[:k]))


def reciprocal_rank(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Reciprocal rank of the first relevant item."""

    for rank, item_id in enumerate(list(recommended)[:k], start=1):
        if item_id in relevant:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Average precision truncated to k."""

    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for rank, item_id in enumerate(list(recommended)[:k], start=1):
        if item_id in relevant:
            hits += 1
            score += hits / rank
    return score / min(len(relevant), k)


def ndcg_at_k(recommended: Iterable[int], relevant: set[int], k: int) -> float:
    """Binary-relevance NDCG truncated to k."""

    top_k = list(recommended)[:k]
    dcg = sum(
        (1.0 / np.log2(rank + 1))
        for rank, item_id in enumerate(top_k, start=1)
        if item_id in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg else 0.0


def catalogue_coverage(recommended_lists: Iterable[Iterable[int]], catalogue: set[int]) -> float:
    """Share of catalogue items exposed by at least one recommendation."""

    exposed = {item_id for recommendations in recommended_lists for item_id in recommendations}
    return len(exposed & catalogue) / max(len(catalogue), 1)


def novelty(recommended_lists: Iterable[Iterable[int]], item_popularity: dict[int, int]) -> float:
    """Mean self-information of recommended items under training popularity."""

    total = max(sum(item_popularity.values()), 1)
    values = [
        -np.log2(item_popularity.get(item_id, 1) / total)
        for recommendations in recommended_lists
        for item_id in recommendations
    ]
    return float(np.mean(values)) if values else 0.0


def long_tail_exposure(
    recommended_lists: Iterable[Iterable[int]], item_popularity: dict[int, int]
) -> float:
    """Share of recommendation exposure assigned to items at or below median popularity."""

    if not item_popularity:
        return 0.0
    cutoff = float(np.median(list(item_popularity.values())))
    values = [
        item_popularity.get(item_id, 0) <= cutoff
        for recommendations in recommended_lists
        for item_id in recommendations
    ]
    return float(np.mean(values)) if values else 0.0


def bootstrap_mean_ci(
    values: list[float],
    samples: int = 200,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap a confidence interval for a per-user metric."""

    if not values:
        return 0.0, 0.0
    if samples <= 0:
        mean = float(np.mean(values))
        return mean, mean
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(array), size=(samples, len(array)))
    means = array[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))
