"""Train and evaluate the session-aware sequential recommender."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import evaluate_recommender
from smartrec_ai.logging import configure_logging
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.recommenders import SessionSequentialRecommender
from smartrec_ai.reproducibility import seed_everything


def evaluate_next_item(
    model: SessionSequentialRecommender,
    train: pd.DataFrame,
    test: pd.DataFrame,
    k: int,
    relevance_threshold: float,
    max_users: int,
) -> dict[str, float | int]:
    """Evaluate chronological next-item prediction with live prefix updates."""

    test_groups = test.sort_values(["userId", "timestamp", "movieId"]).groupby("userId")
    hits: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []
    users = sorted(int(user_id) for user_id in test_groups.groups)[:max_users]
    train_histories = {
        int(user_id): [int(item_id) for item_id in group.sort_values("timestamp")["movieId"]]
        for user_id, group in train.groupby("userId")
    }
    for user_id in users:
        prefix = list(train_histories.get(user_id, []))[-model.max_history :]
        for row in test_groups.get_group(user_id).itertuples(index=False):
            target = int(row.movieId)
            if float(row.rating) < relevance_threshold or target in prefix:
                if target in model.item_ids:
                    prefix.append(target)
                    prefix = prefix[-model.max_history :]
                continue
            started = time.perf_counter()
            recommendations = model.recommend(
                user_id,
                k=k,
                context={"session_item_ids": prefix},
                exclude_item_ids=set(prefix),
            )
            latencies.append((time.perf_counter() - started) * 1_000.0)
            recommendation_ids = [recommendation.item_id for recommendation in recommendations]
            if target in recommendation_ids:
                rank = recommendation_ids.index(target) + 1
                hits.append(1.0)
                reciprocal_ranks.append(1.0 / rank)
                ndcgs.append(1.0 / np.log2(rank + 1.0))
            else:
                hits.append(0.0)
                reciprocal_ranks.append(0.0)
                ndcgs.append(0.0)
            if target in model.item_ids:
                prefix.append(target)
                prefix = prefix[-model.max_history :]
    if not hits:
        raise ValueError("No evaluable next-item events were found")
    latency_array = np.asarray(latencies, dtype=float)
    return {
        "events": len(hits),
        "hit_rate": float(np.mean(hits)),
        "mrr": float(np.mean(reciprocal_ranks)),
        "ndcg": float(np.mean(ndcgs)),
        "latency_p50_ms": float(np.percentile(latency_array, 50)),
        "latency_p95_ms": float(np.percentile(latency_array, 95)),
    }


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
    sequential = SessionSequentialRecommender(
        max_history=config.sequential.max_history,
        first_order_weight=config.sequential.first_order_weight,
        second_order_weight=config.sequential.second_order_weight,
        recency_weight=config.sequential.recency_weight,
        popularity_weight=config.sequential.popularity_weight,
        transition_horizon=config.sequential.transition_horizon,
        recency_half_life_days=config.sequential.recency_half_life_days,
    )
    sequential.fit(split.train)
    offline = evaluate_recommender(
        sequential,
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
    next_item = evaluate_next_item(
        sequential,
        split.train,
        split.test,
        k=config.evaluation.k,
        relevance_threshold=config.evaluation.minimum_relevance_rating,
        max_users=config.evaluation.max_users,
    )

    report_dir = paths.reports / "sequential"
    model_dir = paths.models / "sequential"
    report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    report = offline.to_dict()
    report.update(
        {
            "training_cutoff_timestamp": int(split.train["timestamp"].max()),
            "transition_count": sequential.transition_count,
            "users_with_sequences": len(sequential.user_sequences),
            "first_order_sources": len(sequential.first_order),
            "second_order_contexts": len(sequential.second_order),
            "next_item_evaluation": next_item,
        }
    )
    (report_dir / "session_sequential.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    sequential.save(model_dir / "session_sequential.pkl")

    known_user = int(sorted(split.train["userId"].unique())[0])
    known_sequence = sequential.user_sequences[known_user][-3:]
    sequential.register_session("demo-session", known_sequence)
    examples = {
        "known_user": known_user,
        "recent_sequence": known_sequence,
        "recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in sequential.recommend(known_user, k=5)
        ],
        "session_recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in sequential.recommend_session("demo-session", k=5)
        ],
        "cold_session_recommendations": [
            {"item_id": recommendation.item_id, "score": recommendation.score}
            for recommendation in sequential.recommend_session("cold-session", k=5)
        ],
        "explanation": sequential.explain(
            known_user, sequential.recommend(known_user, k=1)[0].item_id
        ),
    }
    (report_dir / "session_sequential_examples.json").write_text(
        json.dumps(examples, indent=2), encoding="utf-8"
    )

    result_row = pd.DataFrame(
        [
            {
                "model": offline.model_name,
                "scope": "deterministic demo sample",
                **offline.metrics,
                "ndcg_ci_low": offline.uncertainty["ndcg_ci_low"],
                "ndcg_ci_high": offline.uncertainty["ndcg_ci_high"],
                "latency_p50_ms": offline.latency_ms["p50"],
                "latency_p95_ms": offline.latency_ms["p95"],
            }
        ]
    )
    baseline_path = paths.reports / "hybrid" / "hybrid_comparison.csv"
    if not baseline_path.exists():
        baseline_path = paths.reports / "baselines" / "baseline_comparison.csv"
    if baseline_path.exists():
        comparison = pd.concat([pd.read_csv(baseline_path), result_row], ignore_index=True)
        comparison.sort_values("ndcg", ascending=False).to_csv(
            report_dir / "sequential_comparison.csv", index=False
        )
    print(result_row.to_string(index=False))
    print("next_item", next_item)


if __name__ == "__main__":
    main()
