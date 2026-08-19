import pandas as pd

from smartrec_ai.config import load_config
from smartrec_ai.data.validation import validate_movielens_tables


def _tables(with_duplicate: bool = False) -> dict[str, pd.DataFrame]:
    ratings = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [10, 11, 10, 11],
            "rating": [4.0, 5.0, 3.0, 4.5],
            "timestamp": [1_600_000_000, 1_600_100_000, 1_600_200_000, 1_600_300_000],
        }
    )
    if with_duplicate:
        ratings = pd.concat([ratings, ratings.iloc[[0]]], ignore_index=True)
    return {
        "ratings": ratings,
        "movies": pd.DataFrame(
            {
                "movieId": [10, 11],
                "title": ["Movie A", "Movie B"],
                "genres": ["Drama", "Comedy"],
            }
        ),
        "tags": pd.DataFrame(
            {
                "userId": [1],
                "movieId": [10],
                "tag": ["thoughtful"],
                "timestamp": [1_600_400_000],
            }
        ),
    }


def test_valid_tables_pass_quality_gate() -> None:
    config = load_config("configs/demo.yaml")

    report = validate_movielens_tables(_tables(), config)

    assert report.status == "passed"
    assert report.summary["users"] == 2
    assert report.summary["items"] == 2


def test_duplicate_interactions_fail_quality_gate() -> None:
    config = load_config("configs/demo.yaml")

    report = validate_movielens_tables(_tables(with_duplicate=True), config)

    assert report.status == "failed"
    assert any("duplicate interaction" in error for error in report.errors)
