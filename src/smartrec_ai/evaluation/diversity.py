"""Diversity, novelty, serendipity, and exposure-distribution metrics."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def _gini(values: list[float]) -> float:
    if not values or sum(values) <= 0:
        return 0.0
    array = np.sort(np.asarray(values, dtype=float))
    index = np.arange(1, len(array) + 1)
    return float(
        (2.0 * np.sum(index * array) / (len(array) * np.sum(array))) - (len(array) + 1) / len(array)
    )


def intra_list_diversity(
    recommendation_lists: Iterable[Iterable[int]],
    item_vectors: Any,
    item_to_index: dict[int, int],
) -> float:
    """Mean pairwise cosine dissimilarity within each recommendation list."""

    values: list[float] = []
    for recommendations in recommendation_lists:
        ids = [item_id for item_id in recommendations if item_id in item_to_index]
        if len(ids) < 2:
            continue
        matrix = item_vectors[[item_to_index[item_id] for item_id in ids]]
        similarities = cosine_similarity(matrix)
        upper = similarities[np.triu_indices(len(ids), k=1)]
        values.append(float(np.mean(1.0 - upper)))
    return float(np.mean(values)) if values else 0.0


def serendipity(
    recommendation_lists: Iterable[Iterable[int]],
    user_histories: Iterable[set[int]],
    item_vectors: Any,
    item_to_index: dict[int, int],
) -> float:
    """Mean dissimilarity of recommended items from each user's history."""

    values: list[float] = []
    for recommendations, history in zip(recommendation_lists, user_histories, strict=True):
        history_indices = [item_to_index[item] for item in history if item in item_to_index]
        if not history_indices:
            continue
        for item_id in recommendations:
            index = item_to_index.get(item_id)
            if index is None:
                continue
            similarity = float(
                cosine_similarity(item_vectors[[index]], item_vectors[history_indices]).max()
            )
            values.append(float(np.clip(1.0 - similarity, 0.0, 1.0)))
    return float(np.mean(values)) if values else 0.0


def exposure_metrics(
    recommendation_lists: Iterable[Iterable[int]],
    item_popularity: dict[int, int],
    item_categories: dict[int, set[str]],
) -> dict[str, float]:
    """Measure concentration, long-tail exposure, and category balance."""

    flattened = [item_id for recommendations in recommendation_lists for item_id in recommendations]
    if not flattened:
        return {
            "popularity_bias": 0.0,
            "top_10_exposure_share": 0.0,
            "exposure_gini": 0.0,
            "category_exposure_entropy": 0.0,
            "long_tail_exposure": 0.0,
        }
    counts = Counter(flattened)
    popularity_values = [item_popularity.get(item_id, 0) for item_id in flattened]
    max_popularity = max(item_popularity.values(), default=1)
    long_tail_cutoff = float(np.median(list(item_popularity.values()))) if item_popularity else 0.0
    category_counts: dict[str, float] = {}
    for item_id in flattened:
        categories = item_categories.get(item_id, set()) or {"unknown"}
        for category in categories:
            category_counts[category] = category_counts.get(category, 0.0) + 1.0 / len(categories)
    category_values = np.asarray(list(category_counts.values()), dtype=float)
    probabilities = category_values / max(category_values.sum(), 1.0)
    entropy = -float(np.sum(probabilities * np.log2(np.maximum(probabilities, 1e-12))))
    max_entropy = np.log2(max(len(category_values), 1))
    return {
        "popularity_bias": float(np.mean(np.log1p(popularity_values) / np.log1p(max_popularity))),
        "top_10_exposure_share": float(
            sum(count for _, count in counts.most_common(10)) / len(flattened)
        ),
        "exposure_gini": _gini([float(count) for count in counts.values()]),
        "category_exposure_entropy": float(entropy / max(max_entropy, 1.0)),
        "long_tail_exposure": float(
            np.mean([item_popularity.get(item_id, 0) <= long_tail_cutoff for item_id in flattened])
        ),
    }
