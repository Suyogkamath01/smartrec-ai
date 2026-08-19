"""Vector-index abstractions with an exact CPU path and optional FAISS acceleration."""

from __future__ import annotations

import pickle  # nosec B403
from pathlib import Path
from typing import Any

import numpy as np


def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
    """Return row-normalised float32 vectors without dividing by zero."""

    values = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, 1e-12)


class VectorIndex:
    """Inner-product index with deterministic exact-search fallback.

    FAISS is deliberately optional. The exact implementation keeps the demo
    runnable on a clean CPU environment, while the same interface can use
    ``IndexFlatIP`` when the ``models`` extra is installed.
    """

    def __init__(self, requested_backend: str = "exact") -> None:
        if requested_backend not in {"faiss", "exact"}:
            raise ValueError("requested_backend must be faiss or exact")
        self.requested_backend = requested_backend
        self.backend = "exact"
        self.item_ids: list[int] = []
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self._faiss_index: Any = None

    def fit(self, item_ids: list[int], vectors: np.ndarray) -> VectorIndex:
        """Build an inner-product index over normalised item vectors."""

        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != len(item_ids) or values.shape[0] == 0:
            raise ValueError("Vector index requires a non-empty 2D matrix aligned to item IDs")
        self.item_ids = [int(item_id) for item_id in item_ids]
        self.vectors = _normalise_rows(values)
        self.backend = "exact"
        self._faiss_index = None
        if self.requested_backend == "faiss":
            try:
                import faiss  # type: ignore[import-not-found]
            except ImportError:
                pass
            else:
                index = faiss.IndexFlatIP(self.vectors.shape[1])
                index.add(self.vectors)
                self._faiss_index = index
                self.backend = "faiss"
        return self

    def query(self, vector: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        """Return top-k item IDs and cosine-equivalent inner-product scores."""

        if not self.item_ids:
            return []
        if k < 1:
            return []
        query = _normalise_rows(np.asarray(vector, dtype=np.float32).reshape(1, -1))
        limit = min(int(k), len(self.item_ids))
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(query, limit)
            pairs = [
                (self.item_ids[int(index)], float(score))
                for index, score in zip(indices[0], scores[0], strict=True)
                if int(index) >= 0
            ]
            return sorted(pairs, key=lambda pair: (-pair[1], pair[0]))
        scores = self.vectors @ query[0]
        order = np.argsort(-scores, kind="stable")[:limit]
        return sorted(
            [(self.item_ids[int(index)], float(scores[int(index)])) for index in order],
            key=lambda pair: (-pair[1], pair[0]),
        )

    def save(self, path: Path) -> None:
        """Persist the backend-independent index state."""

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> VectorIndex:
        """Load a serialized vector index."""

        with path.open("rb") as handle:
            loaded = pickle.load(handle)  # nosec B301
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected {cls.__name__}, received {type(loaded).__name__}")
        loaded._rebuild_optional_backend()
        return loaded

    def _rebuild_optional_backend(self) -> None:
        """Recreate the non-pickleable FAISS index when available."""

        self._faiss_index = None
        self.backend = "exact"
        if self.requested_backend != "faiss" or not len(self.item_ids):
            return
        try:
            import faiss  # type: ignore[import-not-found]
        except ImportError:
            return
        index = faiss.IndexFlatIP(self.vectors.shape[1])
        index.add(self.vectors)
        self._faiss_index = index
        self.backend = "faiss"

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_faiss_index"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._rebuild_optional_backend()
