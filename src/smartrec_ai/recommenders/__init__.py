"""Recommender model implementations sharing common interfaces."""

from smartrec_ai.recommenders.base import BaseRecommender, Recommendation
from smartrec_ai.recommenders.baselines import (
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
from smartrec_ai.recommenders.cold_start import ColdStartRecommender, UserOnboardingProfile
from smartrec_ai.recommenders.content import ContentBasedRecommender
from smartrec_ai.recommenders.hybrid import HybridRecommender
from smartrec_ai.recommenders.neural_cf import NeuralCFRecommender
from smartrec_ai.recommenders.neural_sequential import SASRecRecommender
from smartrec_ai.recommenders.sequential import SessionSequentialRecommender

__all__ = [
    "ALSRecommender",
    "BPRRecommender",
    "BaseRecommender",
    "CategoryPopularityRecommender",
    "ContentBasedRecommender",
    "ColdStartRecommender",
    "HybridRecommender",
    "ItemItemCFRecommender",
    "MatrixFactorizationRecommender",
    "NeuralCFRecommender",
    "PopularityRecommender",
    "RandomRecommender",
    "Recommendation",
    "SessionSequentialRecommender",
    "SASRecRecommender",
    "TrendingRecommender",
    "UserOnboardingProfile",
    "UserUserCFRecommender",
]
