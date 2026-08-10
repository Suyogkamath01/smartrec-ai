import pandas as pd

from smartrec_ai.recommenders import SessionSequentialRecommender


def test_session_sequential_recommender_supports_next_item_and_session_state(tmp_path) -> None:
    interactions = pd.DataFrame(
        {
            "userId": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            "movieId": [10, 11, 12, 13, 10, 11, 14, 15, 12, 13, 14, 15],
            "rating": [5.0] * 12,
            "timestamp": list(range(12)),
        }
    )
    model = SessionSequentialRecommender(max_history=4, transition_horizon=3)
    model.fit(interactions)

    recommendations = model.recommend(1, k=2)
    assert recommendations
    assert all(item.item_id not in {10, 11, 12, 13} for item in recommendations)
    assert model.recommend(999, k=2)

    model.register_session("session-1", [12, 13])
    session_recommendations = model.recommend_session("session-1", k=2)
    assert session_recommendations
    assert all(item.item_id not in {12, 13} for item in session_recommendations)
    model.update_session("session-1", session_recommendations[0].item_id)
    assert len(model.sessions["session-1"]) <= 4
    assert model.explain(1, recommendations[0].item_id)["transition_count"] > 0

    path = tmp_path / "sequential.pkl"
    model.save(path)
    loaded = SessionSequentialRecommender.load(path)
    assert loaded.recommend(1, k=2) == recommendations
