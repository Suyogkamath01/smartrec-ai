import pandas as pd

from smartrec_ai.features.text import TfidfTextEncoder
from smartrec_ai.ranking import LearningToRankRecommender, RankingFeatureBuilder
from smartrec_ai.recommenders.content import ContentBasedRecommender
from smartrec_ai.retrieval import TwoTowerRetriever


def test_learning_to_rank_reranks_retrieved_candidates_and_round_trips(tmp_path) -> None:
    train = pd.DataFrame(
        {
            "userId": [1, 1, 1, 2, 2, 2, 3, 3],
            "movieId": [10, 11, 12, 10, 12, 13, 10, 14],
            "rating": [5.0, 4.0, 3.0, 4.0, 5.0, 4.0, 4.0, 5.0],
            "timestamp": list(range(8)),
        }
    )
    validation = pd.DataFrame(
        {
            "userId": [1, 2],
            "movieId": [13, 11],
            "rating": [5.0, 5.0],
            "timestamp": [6, 7],
        }
    )
    items = pd.DataFrame(
        {
            "movieId": [10, 11, 12, 13, 14],
            "genres": ["Drama", "Comedy", "Drama", "Action", "Comedy"],
            "text": [
                "space drama",
                "funny comedy",
                "deep drama",
                "action hero",
                "funny comedy adventure",
            ],
        }
    )
    retriever = TwoTowerRetriever(
        embedding_dimension=8,
        epochs=1,
        negative_samples=1,
        candidate_k=5,
        index_backend="exact",
        seed=11,
    )
    content = ContentBasedRecommender(TfidfTextEncoder(max_features=100, min_df=1))
    model = LearningToRankRecommender(
        retriever,
        RankingFeatureBuilder(content),
        requested_backend="pairwise_linear",
        candidate_k=5,
        epochs=3,
        pairs_per_group=5,
        seed=11,
    )
    model.fit(train, items)
    report = model.fit_ranker(validation)

    recommendations = model.recommend(1, k=2)
    assert recommendations
    assert all(item.item_id not in {10, 11, 12} for item in recommendations)
    assert report["actual_backend"] == "pairwise_linear"
    assert report["rows"] == 4
    assert sum(model.feature_importances().values()) > 0

    path = tmp_path / "ranker.pkl"
    model.save(path)
    loaded = LearningToRankRecommender.load(path)
    assert loaded.recommend(1, k=2) == recommendations
