import pandas as pd

from smartrec_ai.recommenders import (
    ALSRecommender,
    BPRRecommender,
    CategoryPopularityRecommender,
    ItemItemCFRecommender,
    MatrixFactorizationRecommender,
    PopularityRecommender,
    RandomRecommender,
    TrendingRecommender,
    UserUserCFRecommender,
)


def _training_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    interactions = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5],
            "movieId": [10, 11, 12, 10, 12, 13, 10, 13, 11, 14, 12, 14],
            "rating": [5.0, 4.0, 3.0, 4.0, 5.0, 4.0, 5.0, 4.0, 4.0, 5.0, 4.0, 5.0],
            "timestamp": list(range(12)),
        }
    )
    movies = pd.DataFrame(
        {
            "movieId": [10, 11, 12, 13, 14],
            "title": ["A", "B", "C", "D", "E"],
            "genres": ["Drama", "Comedy", "Drama", "Action", "Comedy"],
        }
    )
    return interactions, movies


def test_baseline_models_return_valid_ranked_unseen_items(tmp_path) -> None:
    interactions, movies = _training_data()
    models = [
        RandomRecommender(seed=7),
        PopularityRecommender(),
        TrendingRecommender(),
        CategoryPopularityRecommender(),
        UserUserCFRecommender(n_neighbors=2),
        ItemItemCFRecommender(n_neighbors=2),
        MatrixFactorizationRecommender(factors=2),
        BPRRecommender(factors=2, epochs=2),
        ALSRecommender(factors=2, iterations=1),
    ]
    consumed = set(interactions.loc[interactions["userId"] == 1, "movieId"])

    for model in models:
        model.fit(interactions, movies)
        recommendations = model.recommend(1, k=3)

        assert len(recommendations) <= 3
        assert all(recommendation.item_id not in consumed for recommendation in recommendations)
        assert all(
            left.score >= right.score
            for left, right in zip(recommendations, recommendations[1:], strict=False)
        )
        path = tmp_path / f"{model.model_name}.pkl"
        model.save(path)
        assert type(model).load(path).recommend(1, k=1)
