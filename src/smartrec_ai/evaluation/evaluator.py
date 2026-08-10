"""Leakage-aware offline evaluator for candidate recommendation models."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from smartrec_ai.evaluation.metrics import (
    average_precision_at_k,
    bootstrap_mean_ci,
    catalogue_coverage,
    hit_rate_at_k,
    long_tail_exposure,
    ndcg_at_k,
    novelty,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from smartrec_ai.recommenders.base import BaseRecommender
from smartrec_ai.tracking import dataset_fingerprint, git_commit


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Serializable model evaluation output."""

    model_name: str
    k: int
    evaluated_users: int
    metrics: dict[str, float]
    uncertainty: dict[str, float]
    latency_ms: dict[str, float]
    cohort_metrics: dict[str, dict[str, float]]
    item_cohort_metrics: dict[str, dict[str, float]]
    provenance: dict[str, Any]
    user_metrics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def _cohort(history_size: int) -> str:
    if history_size <= 5:
        return "sparse"
    if history_size <= 50:
        return "medium"
    return "active"


def evaluate_recommender(
    model: BaseRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
    minimum_relevance_rating: float = 4.0,
    max_users: int | None = None,
    bootstrap_samples: int = 200,
    seed: int = 42,
    dataset_path: Path | None = None,
    config_path: Path | None = None,
    dataset_name: str | None = None,
) -> EvaluationResult:
    """Evaluate only against future per-user interactions and enforce sanity checks."""

    required = {"userId", "movieId", "rating"}
    if required - set(train.columns) or required - set(test.columns):
        raise ValueError(f"Train and test must contain {sorted(required)}")
    histories = train.groupby("userId")["movieId"].apply(set).to_dict()
    test_groups = test.groupby("userId", sort=True)
    user_ids = sorted(int(user_id) for user_id in test_groups.groups if user_id in histories)
    if max_users is not None:
        user_ids = user_ids[:max_users]
    item_popularity = {
        int(item_id): int(count) for item_id, count in train.groupby("movieId").size().items()
    }
    catalogue = set(item_popularity)
    popularity_values = np.asarray(list(item_popularity.values()), dtype=float)
    popular_cutoff = float(np.quantile(popularity_values, 0.75))
    long_tail_cutoff = float(np.quantile(popularity_values, 0.50))
    per_user: list[dict[str, float | str]] = []
    recommendation_lists: list[list[int]] = []
    latencies: list[float] = []
    item_cohort_values: dict[str, dict[str, list[float]]] = {
        cohort: {name: [] for name in ("precision", "recall", "ndcg", "hit_rate")}
        for cohort in ("popular", "long_tail")
    }

    for user_id in user_ids:
        user_test = test_groups.get_group(user_id)
        relevant = set(
            int(item_id)
            for item_id in user_test.loc[user_test["rating"] >= minimum_relevance_rating, "movieId"]
        )
        if not relevant:
            continue
        started = time.perf_counter()
        recommendations = model.recommend(user_id=user_id, k=k)
        latency = (time.perf_counter() - started) * 1_000.0
        latencies.append(latency)
        recommended_ids = [recommendation.item_id for recommendation in recommendations]
        scores = [recommendation.score for recommendation in recommendations]
        if len(recommended_ids) != len(set(recommended_ids)):
            raise AssertionError(
                f"{model.model_name} returned duplicate recommendations for user {user_id}"
            )
        if any(item_id not in catalogue for item_id in recommended_ids):
            raise AssertionError(
                f"{model.model_name} returned an item outside the training catalogue"
            )
        if set(recommended_ids) & histories[user_id]:
            raise AssertionError(
                f"{model.model_name} returned an already-consumed item for user {user_id}"
            )
        if any(left < right for left, right in zip(scores, scores[1:], strict=False)):
            raise AssertionError(f"{model.model_name} returned scores out of order")
        recommendation_lists.append(recommended_ids)
        for cohort_name, target in (
            (
                "popular",
                {
                    item_id
                    for item_id in relevant
                    if item_id in item_popularity and item_popularity[item_id] >= popular_cutoff
                },
            ),
            (
                "long_tail",
                {
                    item_id
                    for item_id in relevant
                    if item_id in item_popularity and item_popularity[item_id] <= long_tail_cutoff
                },
            ),
        ):
            if target:
                item_cohort_values[cohort_name]["precision"].append(
                    precision_at_k(recommended_ids, target, k)
                )
                item_cohort_values[cohort_name]["recall"].append(
                    recall_at_k(recommended_ids, target, k)
                )
                item_cohort_values[cohort_name]["ndcg"].append(
                    ndcg_at_k(recommended_ids, target, k)
                )
                item_cohort_values[cohort_name]["hit_rate"].append(
                    hit_rate_at_k(recommended_ids, target, k)
                )
        history_size = len(histories[user_id])
        per_user.append(
            {
                "user_id": float(user_id),
                "cohort": _cohort(history_size),
                "precision": precision_at_k(recommended_ids, relevant, k),
                "recall": recall_at_k(recommended_ids, relevant, k),
                "map": average_precision_at_k(recommended_ids, relevant, k),
                "mrr": reciprocal_rank(recommended_ids, relevant, k),
                "ndcg": ndcg_at_k(recommended_ids, relevant, k),
                "hit_rate": hit_rate_at_k(recommended_ids, relevant, k),
            }
        )

    if not per_user:
        raise ValueError("No evaluable users with relevant future interactions were found")
    metric_names = ("precision", "recall", "map", "mrr", "ndcg", "hit_rate")
    metrics = {name: float(np.mean([row[name] for row in per_user])) for name in metric_names}
    metrics.update(
        {
            "coverage": catalogue_coverage(recommendation_lists, catalogue),
            "novelty": novelty(recommendation_lists, item_popularity),
            "long_tail_exposure": long_tail_exposure(recommendation_lists, item_popularity),
        }
    )
    ndcg_values = [float(row["ndcg"]) for row in per_user]
    ndcg_low, ndcg_high = bootstrap_mean_ci(ndcg_values, bootstrap_samples, seed)
    uncertainty = {"ndcg_ci_low": ndcg_low, "ndcg_ci_high": ndcg_high}
    latency_array = np.asarray(latencies, dtype=float)
    latency_metrics = {
        "p50": float(np.percentile(latency_array, 50)),
        "p95": float(np.percentile(latency_array, 95)),
        "mean": float(np.mean(latency_array)),
    }
    cohort_metrics: dict[str, dict[str, float]] = {}
    for cohort_name in ("sparse", "medium", "active"):
        rows = [row for row in per_user if row["cohort"] == cohort_name]
        if rows:
            cohort_metrics[cohort_name] = {
                name: float(np.mean([row[name] for row in rows])) for name in metric_names
            }
    item_cohort_metrics = {
        cohort: {
            metric: float(np.mean(values)) for metric, values in metric_values.items() if values
        }
        for cohort, metric_values in item_cohort_values.items()
    }
    provenance: dict[str, Any] = {
        "random_seed": int(seed),
        "train_rows": int(len(train)),
        "validation_or_test_rows": int(len(test)),
        "train_users": int(train["userId"].nunique()),
        "test_users": int(test["userId"].nunique()),
        "train_items": int(train["movieId"].nunique()),
        "test_items": int(test["movieId"].nunique()),
        "train_cutoff_timestamp": (
            int(train["timestamp"].max()) if "timestamp" in train and not train.empty else None
        ),
        "evaluation_cutoff_timestamp": (
            int(test["timestamp"].max()) if "timestamp" in test and not test.empty else None
        ),
        "popular_item_cutoff_interactions": popular_cutoff,
        "long_tail_item_cutoff_interactions": long_tail_cutoff,
    }
    if dataset_name is not None:
        provenance["dataset"] = dataset_name
    project_root = config_path.resolve().parents[1] if config_path is not None else None
    if dataset_path is not None:
        resolved_dataset = dataset_path.resolve()
        provenance["dataset_path"] = (
            str(resolved_dataset.relative_to(project_root))
            if project_root is not None and resolved_dataset.is_relative_to(project_root)
            else str(resolved_dataset)
        )
        provenance["dataset_sha256"] = dataset_fingerprint(dataset_path)
    if config_path is not None:
        if project_root is None:
            raise RuntimeError("Project root is required when config_path is provided")
        resolved_config = config_path.resolve()
        provenance["config_path"] = (
            str(resolved_config.relative_to(project_root))
            if project_root is not None and resolved_config.is_relative_to(project_root)
            else str(resolved_config)
        )
        provenance["config_sha256"] = dataset_fingerprint(config_path)
        provenance["git_commit"] = git_commit(project_root)
    return EvaluationResult(
        model_name=model.model_name,
        k=k,
        evaluated_users=len(per_user),
        metrics=metrics,
        uncertainty=uncertainty,
        latency_ms=latency_metrics,
        cohort_metrics=cohort_metrics,
        item_cohort_metrics=item_cohort_metrics,
        provenance=provenance,
        user_metrics=[dict(row) for row in per_user],
    )


def comparison_table(results: list[EvaluationResult]) -> pd.DataFrame:
    """Flatten result objects into a model-comparison table."""

    rows = []
    for result in results:
        rows.append(
            {
                "model": result.model_name,
                "k": result.k,
                "evaluated_users": result.evaluated_users,
                **result.metrics,
                **result.uncertainty,
                "latency_p50_ms": result.latency_ms["p50"],
                "latency_p95_ms": result.latency_ms["p95"],
            }
        )
    return pd.DataFrame(rows).sort_values("ndcg", ascending=False).reset_index(drop=True)


def paired_bootstrap_difference(
    first: EvaluationResult,
    second: EvaluationResult,
    metric: str = "ndcg",
    samples: int = 2_000,
    seed: int = 42,
) -> dict[str, float | int | str]:
    """Estimate a paired per-user metric delta and two-sided bootstrap p-value."""

    first_values = {
        int(row["user_id"]): float(row[metric])
        for row in first.user_metrics
        if metric in row and "user_id" in row
    }
    second_values = {
        int(row["user_id"]): float(row[metric])
        for row in second.user_metrics
        if metric in row and "user_id" in row
    }
    user_ids = sorted(set(first_values) & set(second_values))
    if not user_ids:
        raise ValueError("Paired comparison requires common evaluated users")
    differences = np.asarray(
        [first_values[user_id] - second_values[user_id] for user_id in user_ids], dtype=float
    )
    observed = float(np.mean(differences))
    if samples <= 0:
        return {
            "first_model": first.model_name,
            "second_model": second.model_name,
            "metric": metric,
            "paired_users": len(user_ids),
            "mean_delta": observed,
            "ci_low": observed,
            "ci_high": observed,
            "two_sided_p_value": 1.0,
        }
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    bootstrapped = differences[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(bootstrapped, [0.025, 0.975])
    lower_tail = (float(np.count_nonzero(bootstrapped <= 0.0)) + 1.0) / (samples + 1.0)
    upper_tail = (float(np.count_nonzero(bootstrapped >= 0.0)) + 1.0) / (samples + 1.0)
    p_value = 2.0 * min(lower_tail, upper_tail)
    return {
        "first_model": first.model_name,
        "second_model": second.model_name,
        "metric": metric,
        "paired_users": len(user_ids),
        "mean_delta": observed,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "two_sided_p_value": min(p_value, 1.0),
    }


def evaluate_cold_start_recommender(
    model: BaseRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 10,
    minimum_relevance_rating: float = 4.0,
    max_users: int | None = None,
    bootstrap_samples: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a model with synthetic users that have no historical events.

    The test users' future relevant items are retained as targets, while their
    identifiers are replaced with out-of-catalogue synthetic IDs. This probes
    the model's onboarding/popularity/content fallback rather than its learned
    user-history path and is reported separately from warm-user evaluation.
    """

    required = {"userId", "movieId", "rating"}
    if required - set(train.columns) or required - set(test.columns):
        raise ValueError(f"Train and test must contain {sorted(required)}")
    item_popularity = {
        int(item_id): int(count) for item_id, count in train.groupby("movieId").size().items()
    }
    catalogue = set(item_popularity)
    test_groups = test.groupby("userId", sort=True)
    user_ids = sorted(int(value) for value in test_groups.groups)
    if max_users is not None:
        user_ids = user_ids[:max_users]
    metric_names = ("precision", "recall", "map", "mrr", "ndcg", "hit_rate")
    per_user: list[dict[str, float]] = []
    recommendation_lists: list[list[int]] = []
    latencies: list[float] = []
    for user_id in user_ids:
        relevant = {
            int(item_id)
            for item_id in test_groups.get_group(user_id).loc[
                test_groups.get_group(user_id)["rating"] >= minimum_relevance_rating, "movieId"
            ]
            if int(item_id) in catalogue
        }
        if not relevant:
            continue
        started = time.perf_counter()
        recommendations = model.recommend(1_000_000_000 + user_id, k=k)
        latencies.append((time.perf_counter() - started) * 1_000.0)
        recommended_ids = [recommendation.item_id for recommendation in recommendations]
        if len(recommended_ids) != len(set(recommended_ids)):
            raise AssertionError(f"{model.model_name} returned duplicate cold-start items")
        if any(item_id not in catalogue for item_id in recommended_ids):
            raise AssertionError(f"{model.model_name} returned an invalid cold-start item")
        row = {
            "user_id": float(user_id),
            "precision": precision_at_k(recommended_ids, relevant, k),
            "recall": recall_at_k(recommended_ids, relevant, k),
            "map": average_precision_at_k(recommended_ids, relevant, k),
            "mrr": reciprocal_rank(recommended_ids, relevant, k),
            "ndcg": ndcg_at_k(recommended_ids, relevant, k),
            "hit_rate": hit_rate_at_k(recommended_ids, relevant, k),
        }
        per_user.append(row)
        recommendation_lists.append(recommended_ids)
    if not per_user:
        raise ValueError("No evaluable cold-start users with relevant future items were found")
    metrics = {name: float(np.mean([row[name] for row in per_user])) for name in metric_names}
    metrics.update(
        {
            "coverage": catalogue_coverage(recommendation_lists, catalogue),
            "novelty": novelty(recommendation_lists, item_popularity),
            "long_tail_exposure": long_tail_exposure(recommendation_lists, item_popularity),
        }
    )
    ndcg_values = [row["ndcg"] for row in per_user]
    ci_low, ci_high = bootstrap_mean_ci(ndcg_values, bootstrap_samples, seed)
    latency_array = np.asarray(latencies, dtype=float)
    return {
        "model_name": model.model_name,
        "evaluation": "synthetic cold users",
        "k": k,
        "evaluated_users": len(per_user),
        "metrics": metrics,
        "uncertainty": {"ndcg_ci_low": ci_low, "ndcg_ci_high": ci_high},
        "latency_ms": {
            "p50": float(np.percentile(latency_array, 50)),
            "p95": float(np.percentile(latency_array, 95)),
            "mean": float(np.mean(latency_array)),
        },
        "provenance": {
            "random_seed": int(seed),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_items": int(train["movieId"].nunique()),
            "synthetic_user_id_offset": 1_000_000_000,
        },
    }
