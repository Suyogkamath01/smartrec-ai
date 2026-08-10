"""Train and evaluate all CPU-compatible baseline recommenders on demo data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from smartrec_ai.config import load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import (
    comparison_table,
    evaluate_recommender,
    paired_bootstrap_difference,
)
from smartrec_ai.logging import configure_logging, get_logger
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.recommenders import (
    ALSRecommender,
    BPRRecommender,
    CategoryPopularityRecommender,
    ItemItemCFRecommender,
    MatrixFactorizationRecommender,
    PopularityRecommender,
    RandomRecommender,
    TrendingRecommender,
    UserUserCFRecommender,
)
from smartrec_ai.reproducibility import seed_everything

LOGGER = get_logger(__name__)


def _build_models(config: object, seed: int) -> list[object]:
    settings = config.baselines  # type: ignore[attr-defined]
    return [
        RandomRecommender(seed=seed),
        PopularityRecommender(),
        TrendingRecommender(),
        CategoryPopularityRecommender(),
        UserUserCFRecommender(n_neighbors=settings.neighbors),
        ItemItemCFRecommender(n_neighbors=settings.neighbors),
        MatrixFactorizationRecommender(factors=settings.factors, seed=seed),
        BPRRecommender(factors=settings.factors, epochs=settings.bpr_epochs, seed=seed),
        ALSRecommender(factors=settings.factors, iterations=settings.iterations, seed=seed),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    configure_logging(config.project.log_level)
    seed_everything(config.project.random_seed)
    paths = ProjectPaths.from_config(config, args.config)
    data_root = args.data_root or (paths.sample / config.dataset.name)
    tables = load_movielens_tables(data_root)
    split = temporal_user_last_split(tables["ratings"], config.split)
    output_dir = paths.reports / "baselines"
    model_dir = paths.models / "baselines"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for model in _build_models(config, config.project.random_seed):
        model_name = model.model_name  # type: ignore[attr-defined]
        LOGGER.info("baseline_training_started", model=model_name)
        model.fit(split.train, tables["movies"])  # type: ignore[attr-defined]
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
        result.save(output_dir / f"{model_name}.json")
        model.save(model_dir / f"{model_name}.pkl")  # type: ignore[attr-defined]
        results.append(result)
        LOGGER.info(
            "baseline_training_finished",
            model=model_name,
            ndcg=result.metrics["ndcg"],
            recall=result.metrics["recall"],
            latency_p95_ms=result.latency_ms["p95"],
        )

    table = comparison_table(results)
    table.to_csv(output_dir / "baseline_comparison.csv", index=False)
    (output_dir / "baseline_comparison.json").write_text(
        json.dumps([result.to_dict() for result in results], indent=2),
        encoding="utf-8",
    )
    best = max(results, key=lambda value: value.metrics["ndcg"])
    statistical_comparison = [
        paired_bootstrap_difference(
            best,
            result,
            metric="ndcg",
            samples=2_000,
            seed=config.project.random_seed,
        )
        for result in results
        if result.model_name != best.model_name
    ]
    (output_dir / "baseline_statistical_comparison.json").write_text(
        json.dumps(
            {
                "reference_model": best.model_name,
                "comparison_metric": "ndcg",
                "method": "paired_user bootstrap difference; two-sided percentile p-value",
                "comparisons": statistical_comparison,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    report_lines = [
        "# Baseline comparison",
        "",
        "This table is generated from executed demo-data experiments. It is not a claim about full MovieLens performance; full-data training and evaluation are separate resource-intensive runs.",
        "",
        table.to_markdown(index=False),
        "",
        "## Interpretation policy",
        "",
        "- Accuracy metrics are computed against future test ratings meeting the configured relevance threshold.",
        "- Recommendations exclude every item present in the user’s training history.",
        "- Coverage, novelty, long-tail exposure, and latency are reported alongside relevance.",
        "- NDCG uncertainty is a bootstrap interval over evaluated users.",
    ]
    (output_dir / "baseline_comparison.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
