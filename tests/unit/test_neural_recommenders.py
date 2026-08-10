"""Contract tests for the executable CPU neural recommendation baselines."""

from __future__ import annotations

import pandas as pd

from smartrec_ai.recommenders import NeuralCFRecommender, SASRecRecommender


def _interactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3],
            "movieId": [10, 11, 12, 10, 12, 13, 11, 13],
            "rating": [5.0, 4.0, 5.0, 4.0, 5.0, 4.0, 5.0, 4.0],
            "timestamp": list(range(8)),
        }
    )


def test_neural_cf_is_deterministic_and_excludes_history() -> None:
    frame = _interactions()
    first = NeuralCFRecommender(
        embedding_dimension=4,
        hidden_dimension=8,
        epochs=1,
        max_training_examples=100,
        seed=7,
    ).fit(frame)
    second = NeuralCFRecommender(
        embedding_dimension=4,
        hidden_dimension=8,
        epochs=1,
        max_training_examples=100,
        seed=7,
    ).fit(frame)

    assert [item.item_id for item in first.recommend(1, k=3)] == [
        item.item_id for item in second.recommend(1, k=3)
    ]
    assert not ({10, 11, 12} & {item.item_id for item in first.recommend(1, k=3)})
    assert first.explain(999, 10)["cold_start_user"] is True


def test_sasrec_attention_supports_live_sessions_and_explanations() -> None:
    model = SASRecRecommender(
        embedding_dimension=4,
        max_history=3,
        epochs=1,
        max_training_examples=100,
        seed=7,
    ).fit(_interactions())
    model.register_session("session", [10, 11])
    recommendations = model.recommend_session("session", k=2)

    assert recommendations
    assert all(item.item_id not in {10, 11} for item in recommendations)
    assert sum(model.explain(1, recommendations[0].item_id)["attention_weights"]) > 0.99
