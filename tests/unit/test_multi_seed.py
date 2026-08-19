import pytest
from scripts.run_seed_study import _seed_interval


def test_seed_interval_reports_mean_variation_and_confidence_interval() -> None:
    result = _seed_interval([0.1, 0.2, 0.3])

    assert result["n_seeds"] == 3
    assert result["mean"] == pytest.approx(0.2)
    assert result["std"] > 0.0
    assert result["ci_low"] < result["mean"] < result["ci_high"]
