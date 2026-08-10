"""Train and evaluate the CPU-compatible two-tower retrieval model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import evaluate_recommender
from smartrec_ai.features.text import build_item_text
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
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

    model = TwoTowerRetriever(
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
    model.fit(split.train, items)
    result = evaluate_recommender(
        model,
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
    candidate_result = evaluate_recommender(
        model,
        split.train,
        split.test,
        k=config.retrieval.candidate_k,
        minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
        bootstrap_samples=config.evaluation.bootstrap_samples,
        seed=config.project.random_seed,
        dataset_path=(args.data_root or (paths.sample / config.dataset.name)),
        config_path=args.config,
        dataset_name=config.dataset.name,
    )

    report_dir = paths.reports / "retrieval"
    model_dir = paths.models / "retrieval"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    report = result.to_dict()
    report.update(
        {
            "training_cutoff_timestamp": cutoff,
            "embedding_dimension": model.embedding_dimension,
            "epochs": model.epochs,
            "negative_samples": model.negative_samples,
            "positive_rating_threshold": model.positive_rating_threshold,
            "training_loss": model.training_loss,
            "requested_index_backend": model.index_backend,
            "actual_index_backend": model.vector_index.backend,
            "catalogue_items": len(model.item_ids),
            "candidate_evaluation": candidate_result.to_dict(),
        }
    )
    (report_dir / "two_tower.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    model.save(model_dir / "two_tower.pkl")
    model.vector_index.save(model_dir / "two_tower.index.pkl")

    known_user = int(sorted(split.train["userId"].unique())[0])
    recommendations = model.recommend(known_user, k=5)
    similar_item = model.similar_items(recommendations[0].item_id, k=5) if recommendations else []
    examples = {
        "known_user": known_user,
        "recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in recommendations
        ],
        "explanation": (
            model.explain(known_user, recommendations[0].item_id) if recommendations else None
        ),
        "similar_item": similar_item,
    }
    (report_dir / "two_tower_examples.json").write_text(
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
    baseline_path = paths.reports / "baselines" / "baseline_comparison.csv"
    if baseline_path.exists():
        comparison = pd.concat([pd.read_csv(baseline_path), result_row], ignore_index=True)
        comparison.sort_values("ndcg", ascending=False).to_csv(
            report_dir / "retrieval_comparison.csv", index=False
        )
    print(result_row.to_string(index=False))


if __name__ == "__main__":
    main()
