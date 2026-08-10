import pandas as pd

from smartrec_ai.features.text import TfidfTextEncoder
from smartrec_ai.recommenders import (
    ColdStartRecommender,
    ContentBasedRecommender,
    HybridRecommender,
    MatrixFactorizationRecommender,
    PopularityRecommender,
    TrendingRecommender,
)


def _components() -> tuple[pd.DataFrame, pd.DataFrame, HybridRecommender, ColdStartRecommender]:
    interactions = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5],
            "movieId": [10, 11, 12, 10, 12, 13, 10, 13, 11, 14, 12, 14],
            "rating": [5.0, 4.0, 3.0, 4.0, 5.0, 4.0, 5.0, 4.0, 4.0, 5.0, 4.0, 5.0],
            "timestamp": list(range(12)),
        }
    )
    items = pd.DataFrame(
        {
            "movieId": [10, 11, 12, 13, 14],
            "title": ["A", "B", "C", "D", "E"],
            "genres": ["Drama", "Comedy", "Drama", "Action", "Comedy"],
            "text": ["space drama", "funny comedy", "deep drama", "action hero", "funny comedy"],
        }
    )
    content = ContentBasedRecommender(TfidfTextEncoder(max_features=100, min_df=1))
    popularity = PopularityRecommender()
    trending = TrendingRecommender()
    hybrid = HybridRecommender(
        MatrixFactorizationRecommender(factors=2),
        content,
        popularity,
        trending,
        candidate_pool=4,
    )
    hybrid.fit(interactions, items)
    cold_start = ColdStartRecommender(content, popularity, trending)
    hybrid.cold_start = cold_start
    return interactions, items, hybrid, cold_start


def test_hybrid_blends_signals_and_handles_cold_start() -> None:
    interactions, _, hybrid, cold_start = _components()

    known = hybrid.recommend(1, k=2)
    new_user = hybrid.recommend(
        999,
        k=2,
        context={"preferred_genres": ["Drama"], "liked_item_ids": [10]},
    )
    new_item = cold_start.recommend_for_new_item(9998, "space drama adventure", k=2)
    explanation = hybrid.explain(1, known[0].item_id)

    consumed = set(interactions.loc[interactions["userId"] == 1, "movieId"])
    assert known
    assert all(recommendation.item_id not in consumed for recommendation in known)
    assert new_user
    assert all(recommendation.item_id != 10 for recommendation in new_user)
    assert new_item
    assert explanation["signal_contributions"]


def test_hybrid_unknown_user_and_serialization_are_deterministic(tmp_path) -> None:
    _, _, hybrid, _ = _components()

    unknown = hybrid.recommend(1000, k=2, exclude_item_ids={10})
    assert unknown
    assert all(recommendation.item_id != 10 for recommendation in unknown)
    assert unknown == hybrid.recommend(1000, k=2, exclude_item_ids={10})

    path = tmp_path / "hybrid.pkl"
    hybrid.save(path)
    loaded = HybridRecommender.load(path)
    assert loaded.recommend(1000, k=2, exclude_item_ids={10}) == unknown
