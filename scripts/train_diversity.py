"""Run the Phase 9 accuracy/diversity/exposure trade-off experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.diversity import (
    exposure_metrics,
    intra_list_diversity,
    serendipity,
)
from smartrec_ai.evaluation.evaluator import evaluate_recommender, paired_bootstrap_difference
from smartrec_ai.evaluation.metrics import catalogue_coverage, novelty
from smartrec_ai.explainability import ExplainabilityEngine
from smartrec_ai.features.text import build_item_text
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.ranking import AdaptiveExposureReranker, DiversityReranker
from smartrec_ai.recommenders import SessionSequentialRecommender
from smartrec_ai.reproducibility import seed_everything


def collect_lists(
    model: Any,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int,
    relevance_threshold: float,
) -> tuple[list[list[int]], list[set[int]]]:
    """Collect aligned recommendation lists and training histories."""

    histories = train.groupby("userId")["movieId"].apply(set).to_dict()
    groups = test.groupby("userId")
    lists: list[list[int]] = []
    user_histories: list[set[int]] = []
    for user_id in sorted(groups.groups):
        relevant = groups.get_group(user_id).loc[
            groups.get_group(user_id)["rating"] >= relevance_threshold, "movieId"
        ]
        if relevant.empty or int(user_id) not in histories:
            continue
        recommendations = model.recommend(int(user_id), k=k)
        lists.append([recommendation.item_id for recommendation in recommendations])
        user_histories.append({int(item_id) for item_id in histories[int(user_id)]})
    return lists, user_histories


def diversity_report(
    recommendation_lists: list[list[int]],
    user_histories: list[set[int]],
    item_vectors: Any,
    item_to_index: dict[int, int],
    catalogue: set[int],
    item_popularity: dict[int, int],
    item_categories: dict[int, set[str]],
) -> dict[str, float]:
    """Compute list-level diversity and exposure measures."""

    report = {
        "intra_list_diversity": intra_list_diversity(
            recommendation_lists, item_vectors, item_to_index
        ),
        "serendipity": serendipity(
            recommendation_lists, user_histories, item_vectors, item_to_index
        ),
        "catalogue_coverage": catalogue_coverage(recommendation_lists, catalogue),
        "novelty": novelty(recommendation_lists, item_popularity),
    }
    report.update(exposure_metrics(recommendation_lists, item_popularity, item_categories))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.project.log_level)
    seed_everything(config.project.random_seed)
    paths = ProjectPaths.from_config(config, args.config)
    tables = load_movielens_tables(args.data_root or (paths.sample / config.dataset.name))
    split = temporal_user_last_split(tables["ratings"], config.split)
    cutoff = int(split.train["timestamp"].max())
    items = build_item_text(
        tables["movies"],
        tables["tags"],
        cutoff_timestamp=cutoff,
        include_tags=config.features.include_tags,
    )
    train_item_ids = set(int(item_id) for item_id in split.train["movieId"].unique())
    items = (
        items[items["movieId"].isin(train_item_ids)].sort_values("movieId").reset_index(drop=True)
    )
    base = SessionSequentialRecommender(
        max_history=config.sequential.max_history,
        first_order_weight=config.sequential.first_order_weight,
        second_order_weight=config.sequential.second_order_weight,
        recency_weight=config.sequential.recency_weight,
        popularity_weight=config.sequential.popularity_weight,
        transition_horizon=config.sequential.transition_horizon,
        recency_half_life_days=config.sequential.recency_half_life_days,
    )
    reranker = DiversityReranker(
        base,
        candidate_pool=config.diversity.candidate_pool,
        mmr_lambda=config.diversity.mmr_lambda,
        novelty_weight=config.diversity.novelty_weight,
        long_tail_weight=config.diversity.long_tail_weight,
        serendipity_weight=config.diversity.serendipity_weight,
        max_items_per_category=config.diversity.max_items_per_category,
        max_text_features=config.diversity.max_text_features,
    )
    reranker.fit(split.train, items)
    adaptive_base = SessionSequentialRecommender(
        max_history=config.sequential.max_history,
        first_order_weight=config.sequential.first_order_weight,
        second_order_weight=config.sequential.second_order_weight,
        recency_weight=config.sequential.recency_weight,
        popularity_weight=config.sequential.popularity_weight,
        transition_horizon=config.sequential.transition_horizon,
        recency_half_life_days=config.sequential.recency_half_life_days,
    )
    adaptive_reranker = AdaptiveExposureReranker(
        adaptive_base,
        activity_reference=config.adaptive_reranking.activity_reference,
        session_reference=config.adaptive_reranking.session_reference,
        sparse_user_lambda_delta=config.adaptive_reranking.sparse_user_lambda_delta,
        short_session_lambda_delta=config.adaptive_reranking.short_session_lambda_delta,
        base_long_tail_target=config.adaptive_reranking.base_long_tail_target,
        long_tail_target_boost=config.adaptive_reranking.long_tail_target_boost,
        exposure_balance_weight=config.adaptive_reranking.exposure_balance_weight,
        candidate_pool=config.diversity.candidate_pool,
        mmr_lambda=config.diversity.mmr_lambda,
        novelty_weight=config.diversity.novelty_weight,
        long_tail_weight=config.diversity.long_tail_weight,
        serendipity_weight=config.diversity.serendipity_weight,
        max_items_per_category=config.diversity.max_items_per_category,
        max_text_features=config.diversity.max_text_features,
    )
    adaptive_reranker.fit(split.train, items)
    base_result = evaluate_recommender(
        base,
        split.train,
        split.test,
        k=config.evaluation.k,
        minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
        bootstrap_samples=config.evaluation.bootstrap_samples,
        seed=config.project.random_seed,
        dataset_path=(args.data_root or (paths.sample / config.dataset.name)),
        config_path=args.config,
        dataset_name=config.dataset.name,
    )
    reranked_result = evaluate_recommender(
        reranker,
        split.train,
        split.test,
        k=config.evaluation.k,
        minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
        bootstrap_samples=config.evaluation.bootstrap_samples,
        seed=config.project.random_seed,
        dataset_path=(args.data_root or (paths.sample / config.dataset.name)),
        config_path=args.config,
        dataset_name=config.dataset.name,
    )
    adaptive_result = evaluate_recommender(
        adaptive_reranker,
        split.train,
        split.test,
        k=config.evaluation.k,
        minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
        bootstrap_samples=config.evaluation.bootstrap_samples,
        seed=config.project.random_seed,
        dataset_path=(args.data_root or (paths.sample / config.dataset.name)),
        config_path=args.config,
        dataset_name=config.dataset.name,
    )
    base_lists, base_histories = collect_lists(
        base,
        split.train,
        split.test,
        config.evaluation.k,
        config.evaluation.minimum_relevance_rating,
    )
    reranked_lists, reranked_histories = collect_lists(
        reranker,
        split.train,
        split.test,
        config.evaluation.k,
        config.evaluation.minimum_relevance_rating,
    )
    adaptive_lists, adaptive_histories = collect_lists(
        adaptive_reranker,
        split.train,
        split.test,
        config.evaluation.k,
        config.evaluation.minimum_relevance_rating,
    )
    catalogue = set(reranker.item_ids)
    item_categories = reranker.item_genres
    diversity = {
        "base": diversity_report(
            base_lists,
            base_histories,
            reranker.item_vectors,
            reranker.item_to_index,
            catalogue,
            reranker.item_popularity,
            item_categories,
        ),
        "mmr_exposure": diversity_report(
            reranked_lists,
            reranked_histories,
            reranker.item_vectors,
            reranker.item_to_index,
            catalogue,
            reranker.item_popularity,
            item_categories,
        ),
        "adaptive_context_exposure": diversity_report(
            adaptive_lists,
            adaptive_histories,
            adaptive_reranker.item_vectors,
            adaptive_reranker.item_to_index,
            set(adaptive_reranker.item_ids),
            adaptive_reranker.item_popularity,
            adaptive_reranker.item_genres,
        ),
    }

    known_users = sorted(int(user_id) for user_id in split.train["userId"].unique())
    adaptive_policy_examples = {
        "short_session": adaptive_reranker.policy_snapshot(known_users[0], {"session_length": 1}),
        "long_session": adaptive_reranker.policy_snapshot(known_users[0], {"session_length": 10}),
    }

    sensitivity: dict[str, dict[str, float]] = {}
    original_lambda = reranker.mmr_lambda
    for mmr_lambda in (0.50, 0.75, 0.90):
        reranker.mmr_lambda = mmr_lambda
        result = evaluate_recommender(
            reranker,
            split.train,
            split.test,
            k=config.evaluation.k,
            minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
            max_users=config.evaluation.max_users,
            bootstrap_samples=0,
            seed=config.project.random_seed,
            dataset_path=(args.data_root or (paths.sample / config.dataset.name)),
            config_path=args.config,
            dataset_name=config.dataset.name,
        )
        lists, histories = collect_lists(
            reranker,
            split.train,
            split.test,
            config.evaluation.k,
            config.evaluation.minimum_relevance_rating,
        )
        metrics = diversity_report(
            lists,
            histories,
            reranker.item_vectors,
            reranker.item_to_index,
            catalogue,
            reranker.item_popularity,
            item_categories,
        )
        sensitivity[str(mmr_lambda)] = {
            "ndcg": result.metrics["ndcg"],
            "recall": result.metrics["recall"],
            "intra_list_diversity": metrics["intra_list_diversity"],
            "novelty": metrics["novelty"],
            "serendipity": metrics["serendipity"],
            "long_tail_exposure": metrics["long_tail_exposure"],
        }
    reranker.mmr_lambda = original_lambda

    report_dir = paths.reports / "diversity"
    model_dir = paths.models / "diversity"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "training_cutoff_timestamp": cutoff,
        "base_evaluation": base_result.to_dict(),
        "reranked_evaluation": reranked_result.to_dict(),
        "adaptive_evaluation": adaptive_result.to_dict(),
        "adaptive_vs_mmr": paired_bootstrap_difference(
            adaptive_result,
            reranked_result,
            metric="ndcg",
            samples=config.evaluation.bootstrap_samples,
            seed=config.project.random_seed,
        ),
        "diversity_metrics": diversity,
        "adaptive_policy_examples": adaptive_policy_examples,
        "mmr_lambda_sensitivity": sensitivity,
        "parameters": {
            "mmr_lambda": original_lambda,
            "candidate_pool": config.diversity.candidate_pool,
            "max_items_per_category": config.diversity.max_items_per_category,
            "novelty_weight": config.diversity.novelty_weight,
            "long_tail_weight": config.diversity.long_tail_weight,
            "serendipity_weight": config.diversity.serendipity_weight,
            "adaptive_reranking": config.adaptive_reranking.model_dump(),
        },
    }
    (report_dir / "diversity_tradeoff.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    reranker.save(model_dir / "mmr_exposure_reranker.pkl")
    adaptive_reranker.save(model_dir / "adaptive_context_exposure_reranker.pkl")

    known_user = int(sorted(split.train["userId"].unique())[0])
    example_recommendations = reranker.recommend(known_user, k=5)
    examples = {
        "known_user": known_user,
        "recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in example_recommendations
        ],
        "explanation": (
            ExplainabilityEngine().explain(reranker, known_user, example_recommendations[0].item_id)
            if example_recommendations
            else None
        ),
    }
    (report_dir / "diversity_examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )

    comparison = pd.DataFrame(
        [
            {"model": "base_sequential", **base_result.metrics},
            {"model": "mmr_exposure", **reranked_result.metrics},
            {"model": "adaptive_context_exposure", **adaptive_result.metrics},
        ]
    ).sort_values("ndcg", ascending=False)
    comparison.to_csv(report_dir / "diversity_comparison.csv", index=False)
    print(comparison.to_string(index=False))
    print(json.dumps(diversity, indent=2))


if __name__ == "__main__":
    main()
