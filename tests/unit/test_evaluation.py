import pandas as pd

from smartrec_ai.evaluation.evaluator import evaluate_recommender
from smartrec_ai.recommenders import PopularityRecommender


def test_evaluator_reports_accuracy_coverage_and_latency() -> None:
    train = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2, 3, 3],
            "movieId": [10, 11, 10, 12, 11, 12],
            "rating": [5.0, 4.0, 5.0, 4.0, 4.0, 5.0],
        }
    )
    test = pd.DataFrame(
        {
            "userId": [1, 2, 3],
            "movieId": [12, 11, 10],
            "rating": [5.0, 4.5, 5.0],
        }
    )
    model = PopularityRecommender().fit(train)

    result = evaluate_recommender(
        model,
        train,
        test,
        k=2,
        max_users=3,
        bootstrap_samples=20,
    )

    assert result.evaluated_users == 3
    assert 0.0 <= result.metrics["ndcg"] <= 1.0
    assert 0.0 <= result.metrics["coverage"] <= 1.0
    assert result.latency_ms["p95"] >= result.latency_ms["p50"]
    assert result.uncertainty["ndcg_ci_low"] <= result.uncertainty["ndcg_ci_high"]
