import pandas as pd

from smartrec_ai.features.text import TfidfTextEncoder, build_item_text
from smartrec_ai.recommenders import ContentBasedRecommender


def test_item_text_respects_temporal_tag_cutoff() -> None:
    items = pd.DataFrame(
        {
            "movieId": [10, 11],
            "title": ["Space Journey", "Courtroom Drama"],
            "genres": ["Sci-Fi", "Drama"],
        }
    )
    tags = pd.DataFrame(
        {
            "movieId": [10, 10],
            "tag": ["classic", "future-only"],
            "timestamp": [10, 20],
        }
    )

    enriched = build_item_text(items, tags, cutoff_timestamp=10)

    assert "classic" in enriched.loc[enriched["movieId"] == 10, "text"].iloc[0]
    assert "future-only" not in enriched.loc[enriched["movieId"] == 10, "text"].iloc[0]


def test_content_recommender_returns_similar_unseen_items_and_explanation() -> None:
    interactions = pd.DataFrame(
        {
            "userId": [1, 1, 2, 2],
            "movieId": [10, 11, 10, 12],
            "rating": [5.0, 4.0, 5.0, 4.0],
            "timestamp": [1, 2, 3, 4],
        }
    )
    items = pd.DataFrame(
        {
            "movieId": [10, 11, 12, 13],
            "title": ["Space Journey", "Space Mission", "Courtroom Drama", "Space Rescue"],
            "genres": ["Sci-Fi", "Sci-Fi", "Drama", "Sci-Fi"],
            "text": [
                "space journey sci-fi",
                "space mission sci-fi",
                "courtroom drama",
                "space rescue sci-fi",
            ],
        }
    )
    model = ContentBasedRecommender(TfidfTextEncoder(max_features=100, min_df=1)).fit(
        interactions, items
    )

    recommendations = model.recommend(1, k=2)
    similar = model.similar_items(10, k=2)
    explanation = model.explain(1, recommendations[0].item_id)

    assert recommendations
    assert all(item.item_id not in {10, 11} for item in recommendations)
    assert similar
    assert all(item_id != 10 for item_id, _ in similar)
    assert explanation["model"] == "content_tfidf"
    assert explanation["similarity"] >= 0.0
