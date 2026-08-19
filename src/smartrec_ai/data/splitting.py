"""Leakage-resistant chronological train/validation/test splitting."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from smartrec_ai.config import SplitSettings


@dataclass(frozen=True, slots=True)
class TemporalSplitResult:
    """A split with explicit row-level labels and summary metadata."""

    labelled: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    summary: dict[str, Any]


def temporal_user_last_split(
    interactions: pd.DataFrame,
    settings: SplitSettings,
) -> TemporalSplitResult:
    """Assign each user's latest interactions to validation and test sets.

    Rows are sorted by timestamp and stable item-id tie breakers. Per-user
    counts are computed before assigning labels, which keeps the operation
    vectorised and avoids a user-level Python loop on large datasets.
    """

    required = {"userId", "movieId", "timestamp"}
    missing = required - set(interactions.columns)
    if missing:
        raise ValueError(f"Interactions are missing split columns: {sorted(missing)}")
    if not 0 < settings.validation_fraction < 1 or not 0 < settings.test_fraction < 1:
        raise ValueError("Validation and test fractions must be between zero and one")

    ordered = interactions.copy()
    ordered = ordered.sort_values(
        ["userId", "timestamp", "movieId"],
        kind="mergesort",
    ).reset_index(drop=True)
    counts = ordered.groupby("userId", sort=False).size()
    available = (counts - settings.min_train_interactions).clip(lower=0)
    requested_test = counts.map(
        lambda value: max(1, math.ceil(float(value) * settings.test_fraction))
    )
    test_counts = requested_test.where(available > 0, 0).clip(upper=available)
    remaining = available - test_counts
    requested_validation = counts.map(
        lambda value: max(1, math.ceil(float(value) * settings.validation_fraction))
    )
    validation_counts = requested_validation.where(remaining > 0, 0).clip(upper=remaining)

    reverse_rank = ordered.groupby("userId", sort=False).cumcount(ascending=False)
    per_user_test = ordered["userId"].map(test_counts)
    per_user_validation = ordered["userId"].map(validation_counts)
    labels = pd.Series("train", index=ordered.index, dtype="string")
    labels.loc[reverse_rank < per_user_test] = "test"
    labels.loc[
        (reverse_rank >= per_user_test) & (reverse_rank < per_user_test + per_user_validation)
    ] = "validation"
    ordered["split"] = labels

    result = TemporalSplitResult(
        labelled=ordered,
        train=ordered.loc[ordered["split"] == "train"].copy(),
        validation=ordered.loc[ordered["split"] == "validation"].copy(),
        test=ordered.loc[ordered["split"] == "test"].copy(),
        summary={
            "rows": int(len(ordered)),
            "train_rows": int((labels == "train").sum()),
            "validation_rows": int((labels == "validation").sum()),
            "test_rows": int((labels == "test").sum()),
            "users": int(ordered["userId"].nunique()),
            "users_with_validation": int(result_count_users(labels, ordered, "validation")),
            "users_with_test": int(result_count_users(labels, ordered, "test")),
            "strategy": settings.strategy,
        },
    )
    assert_no_future_leakage(result)
    return result


def result_count_users(labels: pd.Series, ordered: pd.DataFrame, split: str) -> int:
    """Count users represented in a split without relying on index alignment."""

    return int(ordered.loc[labels == split, "userId"].nunique())


def assert_no_future_leakage(result: TemporalSplitResult) -> None:
    """Assert that no training timestamp occurs after an evaluation timestamp."""

    for user_id, user_rows in result.labelled.groupby("userId", sort=False):
        train_times = user_rows.loc[user_rows["split"] == "train", "timestamp"]
        validation_times = user_rows.loc[user_rows["split"] == "validation", "timestamp"]
        test_times = user_rows.loc[user_rows["split"] == "test", "timestamp"]
        if (
            not train_times.empty
            and not validation_times.empty
            and int(train_times.max()) > int(validation_times.min())
        ):
            raise AssertionError(
                f"Temporal leakage for user {user_id}: train occurs after validation"
            )
        if (
            not train_times.empty
            and not test_times.empty
            and int(train_times.max()) > int(test_times.min())
        ):
            raise AssertionError(f"Temporal leakage for user {user_id}: train occurs after test")
        if (
            not validation_times.empty
            and not test_times.empty
            and int(validation_times.max()) > int(test_times.min())
        ):
            raise AssertionError(
                f"Temporal leakage for user {user_id}: validation occurs after test"
            )


def persist_temporal_split(result: TemporalSplitResult, output_dir: Path) -> Path:
    """Persist split CSVs and a compact manifest for downstream jobs."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("train", result.train),
        ("validation", result.validation),
        ("test", result.test),
        ("labelled", result.labelled),
    ):
        frame.to_csv(output_dir / f"{name}.csv", index=False)
    manifest = output_dir / "split_manifest.json"
    manifest.write_text(json.dumps(result.summary, indent=2), encoding="utf-8")
    return manifest
