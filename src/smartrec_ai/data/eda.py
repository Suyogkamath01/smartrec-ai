"""Reproducible MovieLens EDA summaries, plots, and written interpretations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from smartrec_ai.config import AppConfig
from smartrec_ai.data.validation import DataQualityReport
from smartrec_ai.logging import get_logger
from smartrec_ai.paths import ProjectPaths

LOGGER = get_logger(__name__)


def _save_figure(figure: plt.Figure, output_path: Path, dpi: int) -> None:
    figure.tight_layout()
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def _plot_rating_distribution(ratings: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    ratings["rating"].value_counts().sort_index().plot.bar(ax=axis, color="#2563eb")
    axis.set_title("MovieLens rating distribution")
    axis.set_xlabel("Rating")
    axis.set_ylabel("Number of ratings")
    axis.text(
        0.02,
        -0.25,
        "Interpretation: the distribution indicates whether the benchmark is dominated by positive feedback.",
        transform=axis.transAxes,
        fontsize=9,
    )
    _save_figure(figure, output_dir / "rating_distribution.png", dpi)


def _plot_activity_distributions(ratings: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    user_counts = ratings.groupby("userId").size().sort_values(ascending=False)
    item_counts = ratings.groupby("movieId").size().sort_values(ascending=False)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(user_counts, bins=50, color="#0f766e", log=True)
    axes[0].set_title("User activity distribution")
    axes[0].set_xlabel("Ratings per user")
    axes[0].set_ylabel("Users (log scale)")
    axes[1].hist(item_counts, bins=50, color="#9333ea", log=True)
    axes[1].set_title("Item popularity distribution")
    axes[1].set_xlabel("Ratings per item")
    axes[1].set_ylabel("Items (log scale)")
    figure.text(
        0.5,
        -0.03,
        "Interpretation: skewed activity motivates sparse matrices, popularity baselines, and cohort evaluation.",
        ha="center",
        fontsize=9,
    )
    _save_figure(figure, output_dir / "activity_distributions.png", dpi)


def _plot_long_tail(ratings: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    item_counts = (
        ratings.groupby("movieId").size().sort_values(ascending=False).reset_index(drop=True)
    )
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(range(1, len(item_counts) + 1), item_counts, color="#dc2626", linewidth=1)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_title("Item popularity long tail")
    axis.set_xlabel("Item rank (log scale)")
    axis.set_ylabel("Interactions (log scale)")
    axis.text(
        0.02,
        -0.22,
        "Interpretation: a long tail makes catalogue coverage and long-tail exposure important objectives.",
        transform=axis.transAxes,
        fontsize=9,
    )
    _save_figure(figure, output_dir / "item_popularity_long_tail.png", dpi)


def _plot_temporal_trends(ratings: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    dated = ratings.assign(
        event_time=pd.to_datetime(ratings["timestamp"], unit="s", errors="coerce", utc=True)
    ).dropna(subset=["event_time"])
    monthly = dated.set_index("event_time").resample("ME").size()
    figure, axis = plt.subplots(figsize=(10, 5))
    monthly.plot(ax=axis, color="#0891b2")
    axis.set_title("Ratings over time")
    axis.set_xlabel("Month")
    axis.set_ylabel("Ratings")
    axis.text(
        0.02,
        -0.22,
        "Interpretation: temporal variation supports chronological splits and recency-aware features.",
        transform=axis.transAxes,
        fontsize=9,
    )
    _save_figure(figure, output_dir / "temporal_trends.png", dpi)


def _plot_genres(movies: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    genres = (
        movies["genres"]
        .fillna("(no genres listed)")
        .str.split("|")
        .explode()
        .value_counts()
        .head(20)
    )
    figure, axis = plt.subplots(figsize=(9, 6))
    genres.sort_values().plot.barh(ax=axis, color="#f59e0b")
    axis.set_title("Most common movie genres")
    axis.set_xlabel("Number of movies")
    axis.set_ylabel("Genre")
    axis.text(
        0.02,
        -0.18,
        "Interpretation: category imbalance can affect content similarity and category-level exposure.",
        transform=axis.transAxes,
        fontsize=9,
    )
    _save_figure(figure, output_dir / "genre_distribution.png", dpi)


def _summary(ratings: pd.DataFrame, movies: pd.DataFrame, tags: pd.DataFrame) -> dict[str, Any]:
    users = int(ratings["userId"].nunique())
    items = int(ratings["movieId"].nunique())
    interactions = int(len(ratings))
    possible = users * items
    user_counts = ratings.groupby("userId").size()
    item_counts = ratings.groupby("movieId").size()
    return {
        "users": users,
        "items": items,
        "interactions": interactions,
        "sparsity": 1.0 - interactions / possible if possible else 1.0,
        "rating_mean": float(ratings["rating"].mean()),
        "rating_median": float(ratings["rating"].median()),
        "rating_std": float(ratings["rating"].std()),
        "user_activity_mean": float(user_counts.mean()),
        "user_activity_median": float(user_counts.median()),
        "user_activity_p95": float(user_counts.quantile(0.95)),
        "item_activity_mean": float(item_counts.mean()),
        "item_activity_median": float(item_counts.median()),
        "item_activity_p95": float(item_counts.quantile(0.95)),
        "items_with_one_interaction": int((item_counts == 1).sum()),
        "items_with_at_most_five_interactions": int((item_counts <= 5).sum()),
        "tag_rows": int(len(tags)),
        "movies_with_tags": int(tags["movieId"].nunique()),
        "metadata_completeness": float(movies[["title", "genres"]].notna().mean().mean()),
        "min_timestamp_utc": pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
        .min()
        .isoformat(),
        "max_timestamp_utc": pd.to_datetime(ratings["timestamp"], unit="s", utc=True)
        .max()
        .isoformat(),
    }


def generate_eda_report(
    tables: dict[str, pd.DataFrame],
    quality_report: DataQualityReport,
    config: AppConfig,
    paths: ProjectPaths,
) -> Path:
    """Generate plots, JSON statistics, and interpretation-first Markdown."""

    output_dir = paths.reports / config.eda.output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    ratings = tables["ratings"]
    movies = tables["movies"]
    tags = tables["tags"]
    plot_ratings = ratings.sample(
        n=min(len(ratings), config.eda.max_points_per_plot),
        random_state=config.project.random_seed,
    )
    _plot_rating_distribution(plot_ratings, output_dir, config.eda.figure_dpi)
    _plot_activity_distributions(ratings, output_dir, config.eda.figure_dpi)
    _plot_long_tail(ratings, output_dir, config.eda.figure_dpi)
    _plot_temporal_trends(plot_ratings, output_dir, config.eda.figure_dpi)
    _plot_genres(movies, output_dir, config.eda.figure_dpi)

    summary = _summary(ratings, movies, tags)
    (output_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = output_dir / "eda_report.md"
    report.write_text(
        "\n".join(
            [
                "# MovieLens 25M exploratory analysis",
                "",
                "This report is generated from the validated native MovieLens tables. It does not infer clicks, purchases, devices, or sessions, which are outside the native benchmark and will be handled by a separate event-simulation track.",
                "",
                "## Data-quality gate",
                "",
                f"- Validation status: **{quality_report.status}**",
                f"- Errors: {len(quality_report.errors)}",
                f"- Warnings: {len(quality_report.warnings)}",
                "",
                "## Key statistics",
                "",
                *(f"- `{key}`: `{value}`" for key, value in summary.items()),
                "",
                "## Interpretation and modelling decisions",
                "",
                "- The user-item matrix is sparse, so later recommenders will use sparse representations and evaluate cold/sparse users separately.",
                "- The popularity curve is expected to be long-tailed; popularity-only baselines are necessary, but coverage, novelty, and long-tail exposure must also be measured.",
                "- Ratings are timestamped, so all evaluation splits will be chronological and user history will be truncated at the split boundary.",
                "- Genres and tags provide content signals for cold-start and hybrid models, while metadata completeness will be reported rather than assumed.",
                "- Native MovieLens has no session identifiers or device context; those features will only enter through a clearly labelled simulated-event experiment.",
                "",
                "## Figures",
                "",
                "- [Rating distribution](rating_distribution.png)",
                "- [Activity distributions](activity_distributions.png)",
                "- [Item popularity long tail](item_popularity_long_tail.png)",
                "- [Temporal trends](temporal_trends.png)",
                "- [Genre distribution](genre_distribution.png)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    LOGGER.info("eda_report_generated", output_dir=str(output_dir))
    return report
