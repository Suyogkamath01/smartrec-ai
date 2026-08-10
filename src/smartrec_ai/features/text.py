"""Leakage-aware classical and transformer text representations for items."""

from __future__ import annotations

import pickle  # nosec B403
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TextEncoder(Protocol):
    """Protocol implemented by classical and transformer item encoders."""

    encoder_name: str
    item_ids: list[int]

    def fit(self, items: pd.DataFrame) -> Self:
        """Fit on item text."""

    def transform(self, texts: Sequence[str]) -> Any:
        """Transform new item text into the fitted representation space."""

    def similar_items(self, item_id: int, k: int = 10) -> list[tuple[int, float]]:
        """Return the nearest semantic items."""


def build_item_text(
    items: pd.DataFrame,
    tags: pd.DataFrame | None = None,
    cutoff_timestamp: int | None = None,
    include_tags: bool = True,
) -> pd.DataFrame:
    """Create item documents from metadata and tags frozen at a training cutoff.

    A cutoff is important when tags are timestamped: using tags created after
    the training boundary would leak future information into content features.
    """

    required = {"movieId", "title", "genres"}
    if required - set(items.columns):
        raise ValueError(
            f"Item metadata is missing columns: {sorted(required - set(items.columns))}"
        )
    enriched = items.copy()
    enriched["text"] = (
        enriched["title"].fillna("").astype(str)
        + " genres "
        + enriched["genres"].fillna("").astype(str).str.replace("|", " ", regex=False)
    ).str.strip()
    if include_tags and tags is not None and not tags.empty:
        usable_tags = tags.copy()
        if cutoff_timestamp is not None and "timestamp" in usable_tags:
            usable_tags = usable_tags.loc[usable_tags["timestamp"] <= cutoff_timestamp]
        tag_text = usable_tags.groupby("movieId")["tag"].apply(
            lambda values: " ".join(str(value) for value in values.dropna())
        )
        enriched["text"] = (
            enriched["text"] + " tags " + enriched["movieId"].map(tag_text).fillna("").astype(str)
        ).str.strip()
    return enriched


class TfidfTextEncoder:
    """Sparse TF-IDF item encoder with exact cosine nearest-neighbour search."""

    encoder_name = "tfidf"

    def __init__(
        self,
        max_features: int = 20_000,
        min_df: int = 2,
        ngram_max: int = 2,
    ) -> None:
        self.max_features = max_features
        self.min_df = min_df
        self.ngram_max = ngram_max
        self.vectorizer: TfidfVectorizer | None = None
        self.item_ids: list[int] = []
        self.matrix = csr_matrix((0, 0), dtype=np.float32)
        self.item_to_index: dict[int, int] = {}

    def fit(self, items: pd.DataFrame) -> Self:
        if not {"movieId", "text"}.issubset(items.columns):
            raise ValueError("Text encoding requires movieId and text columns")
        self.item_ids = [int(item_id) for item_id in items["movieId"]]
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.item_ids)}
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            sublinear_tf=True,
            ngram_range=(1, self.ngram_max),
            min_df=self.min_df,
            max_features=self.max_features,
        )
        self.matrix = (
            self.vectorizer.fit_transform(items["text"].fillna("")).tocsr().astype(np.float32)
        )
        return self

    def transform(self, texts: Sequence[str]) -> csr_matrix:
        if self.vectorizer is None:
            raise RuntimeError("TF-IDF encoder must be fitted before transform")
        return self.vectorizer.transform(texts).tocsr().astype(np.float32)

    def similar_items(self, item_id: int, k: int = 10) -> list[tuple[int, float]]:
        if item_id not in self.item_to_index:
            return []
        index = self.item_to_index[item_id]
        scores = cosine_similarity(self.matrix[index], self.matrix).ravel()
        scores[index] = -1.0
        order = np.argsort(-scores)[:k]
        return [(self.item_ids[int(index)], float(scores[int(index)])) for index in order]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> Self:
        with path.open("rb") as handle:
            loaded = pickle.load(handle)  # nosec B301
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__}, received {type(loaded).__name__}")
        return loaded


class SentenceTransformerTextEncoder:
    """Optional dense encoder using an open Sentence Transformers checkpoint."""

    encoder_name = "sentence_transformer"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.item_ids: list[int] = []
        self.matrix = np.empty((0, 0), dtype=np.float32)
        self.item_to_index: dict[int, int] = {}
        self._model: Any = None

    def fit(self, items: pd.DataFrame) -> Self:
        if not {"movieId", "text"}.issubset(items.columns):
            raise ValueError("Text encoding requires movieId and text columns")
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Sentence Transformers is optional. Install the [models] extra to use this encoder."
            ) from exc
        self._model = SentenceTransformer(self.model_name)
        self.item_ids = [int(item_id) for item_id in items["movieId"]]
        self.item_to_index = {item_id: index for index, item_id in enumerate(self.item_ids)}
        self.matrix = np.asarray(
            self._model.encode(
                items["text"].fillna("").tolist(),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        """Encode new item text using the fitted transformer checkpoint."""

        if self._model is None:
            raise RuntimeError("Sentence Transformer encoder must be fitted before transform")
        return np.asarray(
            self._model.encode(
                list(texts),
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

    def similar_items(self, item_id: int, k: int = 10) -> list[tuple[int, float]]:
        if item_id not in self.item_to_index:
            return []
        index = self.item_to_index[item_id]
        scores = self.matrix @ self.matrix[index]
        scores[index] = -1.0
        order = np.argsort(-scores)[:k]
        return [(self.item_ids[int(index)], float(scores[int(index)])) for index in order]

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_model"] = None
        return state
