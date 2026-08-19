"""Candidate retrieval and vector-index components."""

from smartrec_ai.retrieval.index import VectorIndex
from smartrec_ai.retrieval.two_tower import TwoTowerRetriever

__all__ = ["TwoTowerRetriever", "VectorIndex"]
