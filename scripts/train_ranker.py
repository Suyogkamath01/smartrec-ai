"""Train and evaluate the Phase 7 candidate learning-to-rank pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import evaluate_recommender
from smartrec_ai.features.text import TfidfTextEncoder, build_item_text
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.ranking import LearningToRankRecommender, RankingFeatureBuilder
from smartrec_ai.recommenders.content import ContentBasedRecommender
from smartrec_ai.reproducibility import seed_everything
from smartrec_ai.retrieval import TwoTowerRetriever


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

    retriever = TwoTowerRetriever(
        embedding_dimension=config.retrieval.embedding_dimension,
        epochs=config.retrieval.epochs,
        negative_samples=config.retrieval.negative_samples,
        learning_rate=config.retrieval.learning_rate,
        regularization=config.retrieval.regularization,
        history_weight=config.retrieval.history_weight,
        content_weight=config.retrieval.content_weight,
        positive_rating_threshold=config.retrieval.positive_rating_threshold,
        candidate_k=config.retrieval.candidate_k,
        index_backend=config.retrieval.ann_index,
        max_text_features=config.features.max_text_features,
        seed=config.project.random_seed,
    )
    content_model = ContentBasedRecommender(
        TfidfTextEncoder(
            max_features=config.features.max_text_features,
            min_df=config.features.text_min_df,
            ngram_max=config.features.text_ngram_max,
        )
    )
    feature_builder = RankingFeatureBuilder(content_model)
    ranker = LearningToRankRecommender(
        retriever,
        feature_builder,
        requested_backend=config.ranking.model,
        top_k=config.ranking.top_k,
        candidate_k=config.retrieval.candidate_k,
        epochs=config.ranking.epochs,
        pairs_per_group=config.ranking.pairs_per_group,
        learning_rate=config.ranking.learning_rate,
        regularization=config.ranking.regularization,
        retrieval_prior_weight=config.ranking.retrieval_prior_weight,
        seed=config.project.random_seed,
    )
    ranker.fit(split.train, items)
    training_report = ranker.fit_ranker(
        split.validation,
        relevance_threshold=config.evaluation.minimum_relevance_rating,
    )
    result = evaluate_recommender(
        ranker,
        split.train,
        split.test,
        k=config.ranking.top_k,
        minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
        bootstrap_samples=config.evaluation.bootstrap_samples,
        seed=config.project.random_seed,
        dataset_path=(args.data_root or (paths.sample / config.dataset.name)),
        config_path=args.config,
        dataset_name=config.dataset.name,
    )
    prior_sensitivity: dict[str, dict[str, float]] = {}
    original_prior = ranker.retrieval_prior_weight
    for prior_weight in (0.0, 0.25, 0.50, 0.75, 1.0):
        ranker.retrieval_prior_weight = prior_weight
        sensitivity_result = evaluate_recommender(
            ranker,
            split.train,
            split.test,
            k=config.ranking.top_k,
            minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
            max_users=config.evaluation.max_users,
            bootstrap_samples=0,
            seed=config.project.random_seed,
            dataset_path=(args.data_root or (paths.sample / config.dataset.name)),
            config_path=args.config,
            dataset_name=config.dataset.name,
        )
        prior_sensitivity[str(prior_weight)] = {
            "ndcg": sensitivity_result.metrics["ndcg"],
            "recall": sensitivity_result.metrics["recall"],
            "coverage": sensitivity_result.metrics["coverage"],
        }
    ranker.retrieval_prior_weight = original_prior

    report_dir = paths.reports / "ranking"
    model_dir = paths.models / "ranking"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    report = result.to_dict()
    report.update(
        {
            "training_cutoff_timestamp": cutoff,
            "validation_cutoff_timestamp": int(split.validation["timestamp"].max()),
            "candidate_k": config.retrieval.candidate_k,
            "ranker": training_report,
            "retriever_index_backend": retriever.vector_index.backend,
            "retrieval_prior_sensitivity": prior_sensitivity,
        }
    )
    (report_dir / "learning_to_rank.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    ranker.save(model_dir / "learning_to_rank.pkl")

    known_user = int(sorted(split.train["userId"].unique())[0])
    recommendations = ranker.recommend(known_user, k=config.ranking.top_k)
    examples = {
        "known_user": known_user,
        "recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in recommendations
        ],
        "explanation": (
            ranker.explain(known_user, recommendations[0].item_id) if recommendations else None
        ),
        "feature_importances": ranker.feature_importances(),
    }
    (report_dir / "learning_to_rank_examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )

    result_row = pd.DataFrame(
        [
            {
                "model": result.model_name,
                "scope": "deterministic demo sample",
                **result.metrics,
                "ndcg_ci_low": result.uncertainty["ndcg_ci_low"],
                "ndcg_ci_high": result.uncertainty["ndcg_ci_high"],
                "latency_p50_ms": result.latency_ms["p50"],
                "latency_p95_ms": result.latency_ms["p95"],
            }
        ]
    )
    comparison_source = paths.reports / "hybrid" / "hybrid_comparison.csv"
    if not comparison_source.exists():
        comparison_source = paths.reports / "baselines" / "baseline_comparison.csv"
    if comparison_source.exists():
        comparison = pd.concat([pd.read_csv(comparison_source), result_row], ignore_index=True)
        comparison.sort_values("ndcg", ascending=False).to_csv(
            report_dir / "ranking_comparison.csv", index=False
        )
    print(result_row.to_string(index=False))


if __name__ == "__main__":
    main()
