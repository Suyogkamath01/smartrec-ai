"""Run a repeated-seed baseline study with uncertainty and paired comparisons."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from smartrec_ai.config import AppConfig, load_config
from smartrec_ai.data.movielens import load_movielens_tables
from smartrec_ai.data.splitting import temporal_user_last_split
from smartrec_ai.evaluation.evaluator import (
    EvaluationResult,
    comparison_table,
    evaluate_recommender,
    paired_bootstrap_difference,
)
from smartrec_ai.logging import configure_logging, get_logger
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.recommenders import (
    ALSRecommender,
    BPRRecommender,
    MatrixFactorizationRecommender,
    PopularityRecommender,
)
from smartrec_ai.reproducibility import seed_everything

LOGGER = get_logger(__name__)
ModelName = Literal["popularity", "matrix_factorization", "bpr", "als"]
METRICS = (
    "precision",
    "recall",
    "map",
    "mrr",
    "ndcg",
    "hit_rate",
    "coverage",
    "novelty",
    "long_tail_exposure",
)


def _build_model(config: AppConfig, model_name: ModelName, seed: int) -> object:
    settings = config.baselines
    if model_name == "popularity":
        return PopularityRecommender()
    if model_name == "matrix_factorization":
        return MatrixFactorizationRecommender(factors=settings.factors, seed=seed)
    if model_name == "bpr":
        return BPRRecommender(factors=settings.factors, epochs=settings.bpr_epochs, seed=seed)
    if model_name == "als":
        return ALSRecommender(factors=settings.factors, iterations=settings.iterations, seed=seed)
    raise ValueError(f"Unsupported multi-seed model: {model_name}")


def _seed_interval(values: list[float]) -> dict[str, float | int]:
    """Summarise variation across independent seeds with a t interval."""

    array = np.asarray(values, dtype=float)
    count = len(array)
    mean = float(np.mean(array)) if count else 0.0
    standard_deviation = float(np.std(array, ddof=1)) if count > 1 else 0.0
    if count > 1:
        critical_value = float(student_t.ppf(0.975, count - 1))
        margin = critical_value * standard_deviation / math.sqrt(count)
    else:
        margin = 0.0
    return {
        "n_seeds": count,
        "mean": mean,
        "std": standard_deviation,
        "ci_low": mean - margin,
        "ci_high": mean + margin,
        "min": float(np.min(array)) if count else 0.0,
        "max": float(np.max(array)) if count else 0.0,
    }


def _aggregate_runs(runs: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float | int]]]:
    aggregate: dict[str, dict[str, dict[str, float | int]]] = {}
    for model_name in sorted({str(run["model"]) for run in runs}):
        model_runs = [run for run in runs if run["model"] == model_name]
        aggregate[model_name] = {
            metric: _seed_interval([float(run["metrics"][metric]) for run in model_runs])
            for metric in METRICS
        }
        aggregate[model_name]["latency_p95_ms"] = _seed_interval(
            [float(run["latency_ms"]["p95"]) for run in model_runs]
        )
    return aggregate


def _aggregate_comparisons(comparisons: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for comparison in comparisons:
        key = str(comparison["comparison"])
        grouped.setdefault(key, []).append(float(comparison["mean_delta"]))
    return [
        {
            "comparison": key,
            "metric": "ndcg",
            "reference_model": "popularity",
            "seed_level_deltas": values,
            "aggregate": _seed_interval(values),
        }
        for key, values in sorted(grouped.items())
    ]


def _write_markdown(
    output: Path,
    config: AppConfig,
    seeds: tuple[int, ...],
    models: tuple[ModelName, ...],
    aggregate: dict[str, dict[str, dict[str, float | int]]],
    comparisons: list[dict[str, Any]],
) -> None:
    rows = []
    for model_name in models:
        ndcg = aggregate[model_name]["ndcg"]
        coverage = aggregate[model_name]["coverage"]
        rows.append(
            {
                "model": model_name,
                "seeds": len(seeds),
                "NDCG mean": f"{ndcg['mean']:.5f}",
                "NDCG seed 95% CI": f"[{ndcg['ci_low']:.5f}, {ndcg['ci_high']:.5f}]",
                "NDCG std": f"{ndcg['std']:.5f}",
                "coverage mean": f"{coverage['mean']:.5f}",
                "p95 latency mean (ms)": f"{aggregate[model_name]['latency_p95_ms']['mean']:.2f}",
            }
        )
    table = pd.DataFrame(rows).to_markdown(index=False)
    comparison_rows = []
    for comparison in comparisons:
        aggregate_delta = comparison["aggregate"]
        comparison_rows.append(
            {
                "comparison": comparison["comparison"],
                "mean NDCG delta": f"{aggregate_delta['mean']:.5f}",
                "seed 95% CI": f"[{aggregate_delta['ci_low']:.5f}, {aggregate_delta['ci_high']:.5f}]",
                "std": f"{aggregate_delta['std']:.5f}",
            }
        )
    comparison_table = pd.DataFrame(comparison_rows).to_markdown(index=False)
    text = f"""# Multi-seed baseline stability study

This report is generated from executed demo-data runs using seeds `{list(seeds)}` and models `{list(models)}`. The temporal train/test split is held fixed across seeds; stochastic model initialisation and optimisation are reseeded for each run.

## Methodology

- Dataset: `{config.dataset.name}` demo track.
- Relevance: ratings at or above `{config.evaluation.minimum_relevance_rating}`.
- Maximum evaluated users per run: `{config.multi_seed.max_users}`.
- Per-run uncertainty: bootstrap confidence interval over evaluated users.
- Across-seed uncertainty: two-sided 95% Student-t interval over independent seed means.
- A seed interval describes stability for the selected seeds; it is not evidence of generalisation to other datasets.

## Aggregate results

{table}

## Paired NDCG comparisons against popularity

{comparison_table if comparison_rows else 'No paired comparisons were requested.'}

## Interpretation policy

- The study does not claim that a higher mean is statistically superior unless the reported interval and paired evidence support that conclusion.
- Results are demo-scope measurements and should not be extrapolated to the full MovieLens 25M benchmark.
- The full per-seed records, provenance, and user-level metrics are stored in the JSON artifact.
"""
    output.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--models", nargs="+", choices=ModelName.__args__, default=None)
    parser.add_argument("--max-users", type=int, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    configure_logging(config.project.log_level)
    settings = config.multi_seed
    if not settings.enabled:
        raise SystemExit("Multi-seed study is disabled in configuration")
    seeds = tuple(args.seeds or settings.seeds)
    models = tuple(cast(ModelName, name) for name in (args.models or settings.models))
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Multi-seed study requires at least two distinct seeds")
    if not models:
        raise ValueError("Multi-seed study requires at least one model")
    max_users = args.max_users or settings.max_users
    bootstrap_samples = (
        settings.bootstrap_samples if args.bootstrap_samples is None else args.bootstrap_samples
    )
    if max_users < 1 or bootstrap_samples < 0:
        raise ValueError("max-users must be positive and bootstrap-samples cannot be negative")

    paths = ProjectPaths.from_config(config, args.config)
    data_root = args.data_root or (paths.sample / config.dataset.name)
    tables = load_movielens_tables(data_root)
    split = temporal_user_last_split(tables["ratings"], config.split)
    output_dir = paths.reports / settings.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    result_by_seed_and_model: dict[tuple[int, str], EvaluationResult] = {}
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        seed_everything(seed)
        for model_name in models:
            LOGGER.info("multi_seed_run_started", model=model_name, seed=seed)
            model = _build_model(config, model_name, seed)
            model.fit(split.train, tables["movies"])  # type: ignore[attr-defined]
            result = evaluate_recommender(
                model,
                split.train,
                split.test,
                k=config.evaluation.k,
                minimum_relevance_rating=config.evaluation.minimum_relevance_rating,
                max_users=max_users,
                bootstrap_samples=bootstrap_samples,
                seed=seed,
                dataset_path=data_root,
                config_path=args.config,
                dataset_name=config.dataset.name,
            )
            result_by_seed_and_model[(seed, model_name)] = result
            runs.append(
                {
                    "seed": seed,
                    "model": model_name,
                    "evaluated_users": result.evaluated_users,
                    "metrics": result.metrics,
                    "uncertainty": result.uncertainty,
                    "latency_ms": result.latency_ms,
                    "cohort_metrics": result.cohort_metrics,
                    "item_cohort_metrics": result.item_cohort_metrics,
                    "provenance": result.provenance,
                }
            )

    comparisons: list[dict[str, Any]] = []
    if "popularity" in models:
        for model_name in models:
            if model_name == "popularity":
                continue
            for seed in seeds:
                comparison = paired_bootstrap_difference(
                    result_by_seed_and_model[(seed, model_name)],
                    result_by_seed_and_model[(seed, "popularity")],
                    metric="ndcg",
                    samples=bootstrap_samples,
                    seed=seed,
                )
                comparisons.append(
                    {
                        "seed": seed,
                        "comparison": f"{model_name} - popularity",
                        **comparison,
                    }
                )

    aggregate = _aggregate_runs(runs)
    aggregate_comparisons = _aggregate_comparisons(comparisons)
    payload = {
        "study": "multi_seed_baselines",
        "config": str(args.config.resolve()),
        "dataset": config.dataset.name,
        "seeds": list(seeds),
        "models": list(models),
        "max_users": max_users,
        "bootstrap_samples": bootstrap_samples,
        "split_strategy": config.split.strategy,
        "runs": runs,
        "aggregate": aggregate,
        "paired_comparisons": comparisons,
        "aggregate_paired_comparisons": aggregate_comparisons,
    }
    json_path = output_dir / "multi_seed_study.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    run_table = pd.DataFrame(
        [
            {
                "seed": run["seed"],
                "model": run["model"],
                "evaluated_users": run["evaluated_users"],
                **run["metrics"],
                "ndcg_ci_low": run["uncertainty"]["ndcg_ci_low"],
                "ndcg_ci_high": run["uncertainty"]["ndcg_ci_high"],
                "latency_p95_ms": run["latency_ms"]["p95"],
            }
            for run in runs
        ]
    ).sort_values(["model", "seed"])
    run_table.to_csv(output_dir / "multi_seed_runs.csv", index=False)
    summary_rows = []
    for model_name, metrics in aggregate.items():
        row: dict[str, Any] = {"model": model_name}
        for metric in ("ndcg", "recall", "coverage", "novelty", "long_tail_exposure"):
            row[f"{metric}_mean"] = metrics[metric]["mean"]
            row[f"{metric}_std"] = metrics[metric]["std"]
            row[f"{metric}_ci_low"] = metrics[metric]["ci_low"]
            row[f"{metric}_ci_high"] = metrics[metric]["ci_high"]
        row["latency_p95_mean_ms"] = metrics["latency_p95_ms"]["mean"]
        summary_rows.append(row)
    pd.DataFrame(summary_rows).sort_values("ndcg_mean", ascending=False).to_csv(
        output_dir / "multi_seed_summary.csv", index=False
    )
    _write_markdown(
        output_dir / "multi_seed_study.md",
        config,
        seeds,
        models,
        aggregate,
        aggregate_comparisons,
    )
    print(
        comparison_table(
            [result_by_seed_and_model[(seeds[0], model)] for model in models]
        ).to_string(index=False)
    )
    print(json.dumps({"output": str(json_path), "runs": len(runs), "status": "passed"}, indent=2))


if __name__ == "__main__":
    main()
