import pandas as pd

from smartrec_ai.config import SplitSettings
from smartrec_ai.data.splitting import temporal_user_last_split


def test_temporal_split_keeps_future_interactions_out_of_training() -> None:
    interactions = pd.DataFrame(
        {
            "userId": [1, 1, 1, 1, 2, 2],
            "movieId": [10, 11, 12, 13, 10, 14],
            "timestamp": [1, 2, 3, 4, 5, 6],
            "rating": [4.0, 4.5, 3.0, 5.0, 3.5, 4.0],
        }
    )
    settings = SplitSettings(
        validation_fraction=0.25,
        test_fraction=0.25,
        min_train_interactions=1,
    )

    result = temporal_user_last_split(interactions, settings)

    assert result.summary["train_rows"] == 3
    assert result.summary["validation_rows"] == 1
    assert result.summary["test_rows"] == 2
    for _, user_rows in result.labelled.groupby("userId"):
        train = user_rows.loc[user_rows["split"] == "train", "timestamp"]
        validation = user_rows.loc[user_rows["split"] == "validation", "timestamp"]
        test = user_rows.loc[user_rows["split"] == "test", "timestamp"]
        if not train.empty and not validation.empty:
            assert train.max() <= validation.min()
        if not train.empty and not test.empty:
            assert train.max() <= test.min()
        if not validation.empty and not test.empty:
            assert validation.max() <= test.min()
