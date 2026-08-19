"""Train and evaluate weighted hybrid and cold-start recommendation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import evaluate_cold_start_recommender, evaluate_recommender
from smartrec_ai.features.text import TfidfTextEncoder, build_item_text
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.recommenders import (
    ColdStartRecommender,
    ContentBasedRecommender,
    HybridRecommender,
    MatrixFactorizationRecommender,
    PopularityRecommender,
    TrendingRecommender,
)
from smartrec_ai.reproducibility import seed_everything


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

    collaborative = MatrixFactorizationRecommender(
        factors=config.baselines.factors,
        seed=config.project.random_seed,
    )
    content = ContentBasedRecommender(
        TfidfTextEncoder(
            max_features=config.features.max_text_features,
            min_df=config.features.text_min_df,
            ngram_max=config.features.text_ngram_max,
        )
    )
    popularity = PopularityRecommender()
    trending = TrendingRecommender()
    weights = {
        "collaborative": config.hybrid.collaborative_weight,
        "content": config.hybrid.content_weight,
        "popularity": config.hybrid.popularity_weight,
        "trending": config.hybrid.trending_weight,
    }
    hybrid = HybridRecommender(
        collaborative,
        content,
        popularity,
        trending,
        weights=weights,
        candidate_pool=config.hybrid.candidate_pool,
        score_normalization=config.hybrid.score_normalization,
    )
    hybrid.fit(split.train, items)
    cold_start = ColdStartRecommender(
        content,
        popularity,
        trending,
        exploration_weight=config.hybrid.cold_start_exploration_weight,
    )
    hybrid.cold_start = cold_start
    result = evaluate_recommender(
        hybrid,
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
    cold_start_result = evaluate_cold_start_recommender(
        hybrid,
        split.train,
        split.test,
        k=config.evaluation.k,
        minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
        bootstrap_samples=config.evaluation.bootstrap_samples,
        seed=config.project.random_seed,
    )

    report_dir = paths.reports / "hybrid"
    model_dir = paths.models / "hybrid"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    hybrid_report = result.to_dict()
    hybrid_report["cold_start_evaluation"] = cold_start_result
    (report_dir / "hybrid_weighted.json").write_text(
        json.dumps(hybrid_report, indent=2), encoding="utf-8"
    )
    hybrid.save(model_dir / "hybrid_weighted.pkl")

    known_user = int(sorted(split.train["userId"].unique())[0])
    liked_item = int(split.train.loc[split.train["userId"] == known_user, "movieId"].iloc[0])
    new_user_id = 9_999_999
    cold_recommendations = hybrid.recommend(
        new_user_id,
        k=5,
        context={"preferred_genres": ["Sci-Fi"], "liked_item_ids": [liked_item]},
    )
    new_item_recommendations = cold_start.recommend_for_new_item(
        9_999_998,
        "A new science fiction space exploration adventure with mystery and technology.",
        k=5,
    )
    examples = {
        "training_cutoff_timestamp": cutoff,
        "weights": weights,
        "known_user_explanation": hybrid.explain(
            known_user, hybrid.recommend(known_user, k=1)[0].item_id
        ),
        "new_user_recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in cold_recommendations
        ],
        "new_user_explanation": cold_start.explain(new_user_id, cold_recommendations[0].item_id),
        "new_item_recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in new_item_recommendations
        ],
    }
    (report_dir / "cold_start_examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )

    hybrid_row = pd.DataFrame(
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
    comparison = pd.concat([pd.read_csv(baseline_path), hybrid_row], ignore_index=True)
    comparison.sort_values("ndcg", ascending=False).to_csv(
        report_dir / "hybrid_comparison.csv", index=False
    )
    print(hybrid_row.to_string(index=False))


if __name__ == "__main__":
    main()
