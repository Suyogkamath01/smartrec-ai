import pandas as pd

from smartrec_ai.retrieval import TwoTowerRetriever


def _data() -> tuple[pd.DataFrame, pd.DataFrame]:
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
            "text": [
                "space drama",
                "funny comedy",
                "deep drama",
                "action hero",
                "funny comedy adventure",
            ],
        }
    )
    return interactions, items


def test_two_tower_retrieval_excludes_history_and_round_trips(tmp_path) -> None:
    interactions, items = _data()
    model = TwoTowerRetriever(
        embedding_dimension=8,
        epochs=2,
        negative_samples=1,
        candidate_k=4,
        index_backend="exact",
        seed=7,
    )
    model.fit(interactions, items)

    recommendations = model.recommend(1, k=2)
    consumed = set(interactions.loc[interactions["userId"] == 1, "movieId"])
    assert recommendations
    assert all(recommendation.item_id not in consumed for recommendation in recommendations)
    assert all(
        left.score >= right.score
        for left, right in zip(recommendations, recommendations[1:], strict=False)
    )
    assert model.recommend(999, k=2)
    assert model.similar_items(10, k=2)
    assert len(model.training_loss) == 2

    path = tmp_path / "two_tower.pkl"
    model.save(path)
    loaded = TwoTowerRetriever.load(path)
    assert loaded.recommend(1, k=2) == recommendations
    assert loaded.vector_index.backend == "exact"
