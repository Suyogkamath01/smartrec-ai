"""Offline metrics, cohort analysis, uncertainty, and experiment comparisons."""

from smartrec_ai.evaluation.evaluator import (
    EvaluationResult,
    comparison_table,
    evaluate_recommender,
)
from smartrec_ai.evaluation.scorecard import build_research_scorecard, scorecard_markdown

__all__ = [
    "EvaluationResult",
    "build_research_scorecard",
    "comparison_table",
    "evaluate_recommender",
    "scorecard_markdown",
]
