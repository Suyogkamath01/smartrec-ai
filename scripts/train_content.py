"""Train and evaluate leakage-aware content-based recommendation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import evaluate_recommender
from smartrec_ai.features.text import (
    SentenceTransformerTextEncoder,
    TfidfTextEncoder,
    build_item_text,
)
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.recommenders import ContentBasedRecommender
from smartrec_ai.reproducibility import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--encoder",
        choices=["tfidf", "sentence_transformer"],
        default=None,
        help="Override the configured text representation",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.project.log_level)
    seed_everything(config.project.random_seed)
    paths = ProjectPaths.from_config(config, args.config)
    data_root = args.data_root or (paths.sample / config.dataset.name)
    tables = load_movielens_tables(data_root)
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

    encoder_name = args.encoder or config.features.text_representation
    if encoder_name == "tfidf":
        encoder = TfidfTextEncoder(
            max_features=config.features.max_text_features,
            min_df=config.features.text_min_df,
            ngram_max=config.features.text_ngram_max,
        )
    else:
        encoder = SentenceTransformerTextEncoder(config.features.sentence_transformer_model)
    model = ContentBasedRecommender(encoder)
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
        dataset_path=data_root,
        config_path=args.config,
        dataset_name=config.dataset.name,
    )

    report_dir = paths.reports / "content"
    model_dir = paths.models / "content"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    result.save(report_dir / f"{model.model_name}.json")
    model.save(model_dir / f"{model.model_name}.pkl")

    example_user = int(result_user_id(split.test, split.train))
    example_item = model.recommend(example_user, k=1)[0].item_id
    examples = {
        "encoder": model.model_name,
        "training_cutoff_timestamp": cutoff,
        "metrics": result.to_dict(),
        "similar_items": model.similar_items(example_item, k=5),
        "explanation": model.explain(example_user, example_item),
    }
    (report_dir / "content_examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )
    comparison = {
        "model": model.model_name,
        "scope": "deterministic demo sample",
        **result.metrics,
        "ndcg_ci_low": result.uncertainty["ndcg_ci_low"],
        "ndcg_ci_high": result.uncertainty["ndcg_ci_high"],
        "latency_p50_ms": result.latency_ms["p50"],
        "latency_p95_ms": result.latency_ms["p95"],
    }
    (report_dir / "content_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    print(json.dumps(comparison, indent=2))


def result_user_id(test, train) -> int:
    """Select a deterministic user with a train history and future test row."""

    train_users = set(int(user_id) for user_id in train["userId"].unique())
    for user_id in sorted(int(user_id) for user_id in test["userId"].unique()):
        if user_id in train_users:
            return user_id
    raise ValueError("No user is shared between the train and test splits")


if __name__ == "__main__":
    main()
