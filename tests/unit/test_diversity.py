import pandas as pd

from smartrec_ai.evaluation.diversity import (
    exposure_metrics,
    intra_list_diversity,
    serendipity,
)
from smartrec_ai.explainability import ExplainabilityEngine
from smartrec_ai.ranking import AdaptiveExposureReranker, DiversityReranker
from smartrec_ai.recommenders import SessionSequentialRecommender


def test_mmr_reranker_exposes_diversity_signals_and_round_trips(tmp_path) -> None:
    interactions = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3],
            "movieId": [10, 11, 12, 10, 13, 14, 12, 15],
            "rating": [5.0] * 8,
            "timestamp": list(range(8)),
        }
    )
    items = pd.DataFrame(
        {
            "movieId": [10, 11, 12, 13, 14, 15],
            "genres": ["Drama", "Drama", "Comedy", "Action", "Sci-Fi", "Comedy"],
            "text": [
                "serious drama",
                "another drama",
                "funny comedy",
                "action hero",
                "space science fiction",
                "comedy adventure",
            ],
        }
    )
    reranker = DiversityReranker(
        SessionSequentialRecommender(max_history=3),
        candidate_pool=5,
        mmr_lambda=0.6,
        max_items_per_category=1,
    )
    reranker.fit(interactions, items)
    recommendations = reranker.recommend(1, k=3)
    assert recommendations
    assert all(item.item_id not in {10, 11, 12} for item in recommendations)
    assert all(
        left.score >= right.score
        for left, right in zip(recommendations, recommendations[1:], strict=False)
    )
    explanation = reranker.explain(1, recommendations[0].item_id)
    assert explanation["rerank_contributions"]

    lists = [[item.item_id for item in recommendations]]
    histories = [{10, 11, 12}]
    vector_index = reranker.item_to_index
    assert 0.0 <= intra_list_diversity(lists, reranker.item_vectors, vector_index) <= 1.0
    assert 0.0 <= serendipity(lists, histories, reranker.item_vectors, vector_index) <= 1.0
    exposure = exposure_metrics(lists, reranker.item_popularity, reranker.item_genres)
    assert 0.0 <= exposure["category_exposure_entropy"] <= 1.0

    grounded = ExplainabilityEngine().explain(reranker, 1, recommendations[0].item_id)
    assert grounded["explainability"]["method"] == "model_signal"

    path = tmp_path / "diversity.pkl"
    reranker.save(path)
    loaded = DiversityReranker.load(path)
    assert loaded.recommend(1, k=3) == recommendations


def test_adaptive_reranker_changes_policy_from_observable_context() -> None:
    interactions = pd.DataFrame(
        {
            "userId": [1, 1, 1, 1, 2, 2, 3],
            "movieId": [10, 11, 12, 13, 10, 14, 15],
            "rating": [5.0] * 7,
            "timestamp": list(range(7)),
        }
    )
    items = pd.DataFrame(
        {
            "movieId": [10, 11, 12, 13, 14, 15],
            "genres": ["Drama", "Drama", "Comedy", "Action", "Sci-Fi", "Comedy"],
            "text": ["drama one", "drama two", "comedy", "action", "science", "adventure"],
        }
    )
    reranker = AdaptiveExposureReranker(
        SessionSequentialRecommender(max_history=3),
        candidate_pool=5,
        mmr_lambda=0.8,
        max_items_per_category=2,
    ).fit(interactions, items)

    short = reranker.policy_snapshot(1, {"session_length": 1})
    long = reranker.policy_snapshot(1, {"session_length": 10})
    recommendations = reranker.recommend(1, k=3, context={"session_length": 1})

    assert short["effective_lambda"] < long["effective_lambda"]
    assert short["short_session_signal"] > long["short_session_signal"]
    assert recommendations
    explanation = reranker.explain(1, recommendations[0].item_id)
    assert explanation["model"] == "adaptive_context_exposure_reranker"
    assert "adaptive_policy" in explanation
    assert "adaptive_long_tail_bonus" in explanation["rerank_contributions"]
