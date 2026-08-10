"""Schema, integrity, and distribution checks for MovieLens tables."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from smartrec_ai.config import AppConfig
from smartrec_ai.data.movielens import load_movielens_tables


class TableQualitySummary(BaseModel):
    """Quality measurements for a single input table."""

    rows: int = Field(ge=0)
    columns: list[str]
    missing_by_column: dict[str, int]
    duplicate_rows: int = Field(ge=0)
    invalid_timestamp_rows: int = Field(ge=0)


class DataQualityReport(BaseModel):
    """Machine-readable data-quality report suitable for CI and dashboards."""

    dataset: str
    generated_at_utc: str
    status: Literal["passed", "failed"]
    tables: dict[str, TableQualitySummary]
    summary: dict[str, int | float | str | None]
    errors: list[str]
    warnings: list[str]


EXPECTED_COLUMNS: dict[str, tuple[str, ...]] = {
    "ratings": ("userId", "movieId", "rating", "timestamp"),
    "movies": ("movieId", "title", "genres"),
    "tags": ("userId", "movieId", "tag", "timestamp"),
}


def _table_summary(name: str, frame: pd.DataFrame) -> TableQualitySummary:
    timestamp_invalid = 0
    if "timestamp" in frame.columns:
        parsed = pd.to_datetime(frame["timestamp"], unit="s", errors="coerce", utc=True)
        timestamp_invalid = int(parsed.isna().sum())
    duplicate_subset = [
        column for column in ("userId", "movieId", "timestamp", "tag") if column in frame
    ]
    duplicate_rows = int(frame.duplicated(subset=duplicate_subset or None).sum())
    return TableQualitySummary(
        rows=len(frame),
        columns=[str(column) for column in frame.columns],
        missing_by_column={str(column): int(value) for column, value in frame.isna().sum().items()},
        duplicate_rows=duplicate_rows,
        invalid_timestamp_rows=timestamp_invalid,
    )


def _check_schema(name: str, frame: pd.DataFrame, errors: list[str]) -> None:
    expected = set(EXPECTED_COLUMNS[name])
    actual = set(str(column) for column in frame.columns)
    missing = sorted(expected - actual)
    if missing:
        errors.append(f"{name}: missing required columns {missing}")


def validate_movielens_tables(
    tables: dict[str, pd.DataFrame],
    config: AppConfig,
) -> DataQualityReport:
    """Validate schemas, identifiers, timestamps, duplicates, and sparsity."""

    errors: list[str] = []
    warnings: list[str] = []
    summaries = {name: _table_summary(name, frame) for name, frame in tables.items()}
    for name in EXPECTED_COLUMNS:
        if name not in tables:
            errors.append(f"Missing required table: {name}")
        else:
            _check_schema(name, tables[name], errors)

    ratings = tables.get("ratings", pd.DataFrame())
    movies = tables.get("movies", pd.DataFrame())
    tags = tables.get("tags", pd.DataFrame())

    if not ratings.empty and {"rating", "timestamp"}.issubset(ratings.columns):
        invalid_rating = (~ratings["rating"].between(0.5, 5.0)).sum()
        if invalid_rating:
            errors.append(f"ratings: {int(invalid_rating)} ratings outside the [0.5, 5.0] range")
        invalid_timestamps = summaries["ratings"].invalid_timestamp_rows
        if invalid_timestamps and config.quality.fail_on_invalid_timestamps:
            errors.append(f"ratings: {invalid_timestamps} invalid timestamps")

    if not movies.empty and "movieId" in movies:
        duplicate_items = int(movies["movieId"].duplicated().sum())
        if duplicate_items:
            errors.append(f"movies: {duplicate_items} duplicate movie identifiers")

    if not ratings.empty and not movies.empty and {"movieId"}.issubset(ratings.columns):
        orphan_ratings = int((~ratings["movieId"].isin(movies["movieId"])).sum())
        if orphan_ratings and config.quality.fail_on_orphan_interactions:
            errors.append(f"ratings: {orphan_ratings} interactions reference unknown movies")

    if not tags.empty and not movies.empty and {"movieId"}.issubset(tags.columns):
        orphan_tags = int((~tags["movieId"].isin(movies["movieId"])).sum())
        if orphan_tags:
            warnings.append(f"tags: {orphan_tags} tags reference unknown movies")

    for name, table_summary in summaries.items():
        missing_fraction = sum(table_summary.missing_by_column.values()) / max(
            table_summary.rows * len(table_summary.columns), 1
        )
        if missing_fraction > config.quality.max_missing_fraction:
            errors.append(
                f"{name}: missingness fraction {missing_fraction:.4f} exceeds "
                f"{config.quality.max_missing_fraction:.4f}"
            )
        if (
            table_summary.duplicate_rows
            and config.quality.fail_on_duplicate_interactions
            and name in {"ratings", "tags"}
        ):
            errors.append(f"{name}: {table_summary.duplicate_rows} duplicate interaction rows")

    user_count = int(ratings["userId"].nunique()) if "userId" in ratings else 0
    item_count = int(ratings["movieId"].nunique()) if "movieId" in ratings else 0
    interaction_count = int(len(ratings))
    possible = user_count * item_count
    sparsity = 1.0 - interaction_count / possible if possible else 1.0
    if sparsity >= 0.99:
        warnings.append(f"ratings: extreme user-item sparsity detected ({sparsity:.4%})")

    user_counts = (
        ratings.groupby("userId").size() if "userId" in ratings else pd.Series(dtype="int64")
    )
    item_counts = (
        ratings.groupby("movieId").size() if "movieId" in ratings else pd.Series(dtype="int64")
    )
    global_summary: dict[str, int | float | str | None] = {
        "users": user_count,
        "items": item_count,
        "interactions": interaction_count,
        "sparsity": sparsity,
        "mean_interactions_per_user": float(user_counts.mean()) if not user_counts.empty else 0.0,
        "median_interactions_per_user": (
            float(user_counts.median()) if not user_counts.empty else 0.0
        ),
        "p95_interactions_per_user": (
            float(user_counts.quantile(0.95)) if not user_counts.empty else 0.0
        ),
        "mean_interactions_per_item": float(item_counts.mean()) if not item_counts.empty else 0.0,
        "median_interactions_per_item": (
            float(item_counts.median()) if not item_counts.empty else 0.0
        ),
        "p95_interactions_per_item": (
            float(item_counts.quantile(0.95)) if not item_counts.empty else 0.0
        ),
        "rating_mean": float(ratings["rating"].mean()) if "rating" in ratings else None,
        "rating_std": float(ratings["rating"].std()) if "rating" in ratings else None,
        "min_timestamp_utc": None,
        "max_timestamp_utc": None,
    }
    if "timestamp" in ratings and not ratings.empty:
        timestamps = pd.to_datetime(
            ratings["timestamp"], unit="s", errors="coerce", utc=True
        ).dropna()
        if not timestamps.empty:
            global_summary["min_timestamp_utc"] = timestamps.min().isoformat()
            global_summary["max_timestamp_utc"] = timestamps.max().isoformat()

    return DataQualityReport(
        dataset=config.dataset.name,
        generated_at_utc=datetime.now(UTC).isoformat(),
        status="failed" if errors else "passed",
        tables=summaries,
        summary=global_summary,
        errors=errors,
        warnings=warnings,
    )


def validate_movielens_dataset(
    data_root: Path,
    config: AppConfig,
    report_path: Path | None = None,
) -> tuple[dict[str, pd.DataFrame], DataQualityReport]:
    """Load and validate MovieLens tables, optionally persisting the report."""

    tables = load_movielens_tables(data_root)
    report = validate_movielens_tables(tables, config)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return tables, report
