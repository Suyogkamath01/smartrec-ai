"""Grounded recommendation explanations with optional SHAP support."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


class ExplainabilityEngine:
    """Compose model explanations and measurable local feature evidence."""

    def explain(
        self,
        model: Any,
        user_id: int,
        item_id: int,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a grounded explanation for a model recommendation."""

        explanation = dict(model.explain(user_id, item_id))
        explanation["explainability"] = {"method": "model_signal"}
        feature_importances = getattr(model, "feature_importances", None)
        if callable(feature_importances):
            explanation["explainability"]["global_feature_importances"] = feature_importances()
        local = self._local_linear_contributions(model, user_id, item_id, context)
        if local:
            explanation["explainability"]["local_feature_contributions"] = local
            explanation["explainability"]["method"] = "standardized_linear_contributions"
        shap_result = self._optional_shap(model, user_id, item_id, context)
        if shap_result is not None:
            explanation["explainability"]["shap"] = shap_result
        return explanation

    @staticmethod
    def _local_linear_contributions(
        model: Any, user_id: int, item_id: int, context: Mapping[str, Any] | None
    ) -> dict[str, float]:
        ranker = getattr(model, "ranker", None)
        builder = getattr(model, "feature_builder", None)
        candidate_generator = getattr(model, "candidate_generator", None)
        if ranker is None or builder is None or not hasattr(ranker, "weights"):
            return {}
        if candidate_generator is None:
            return {}
        retrieval_scores = candidate_generator.score(user_id, [item_id], context)
        if int(item_id) not in retrieval_scores:
            return {}
        frame = builder.transform(user_id, [item_id], retrieval_scores, context)
        scaled = (frame.to_numpy(dtype=np.float32)[0] - ranker.mean) / ranker.scale
        values = scaled * ranker.weights
        return {
            name: float(value)
            for name, value in zip(ranker.feature_names, values, strict=True)
            if abs(float(value)) > 1e-9
        }

    @staticmethod
    def _optional_shap(
        model: Any, user_id: int, item_id: int, context: Mapping[str, Any] | None
    ) -> dict[str, Any] | None:
        """Use SHAP for a fitted tree ranker when both model and package exist."""

        ranker = getattr(model, "ranker", None)
        tree_model = getattr(ranker, "model", None)
        if tree_model is None:
            return {"available": False, "reason": "tree_ranker_not_active"}
        try:
            import shap  # type: ignore[import-not-found]
        except ImportError:
            return {"available": False, "reason": "shap_optional_dependency_not_installed"}
        builder = getattr(model, "feature_builder", None)
        candidate_generator = getattr(model, "candidate_generator", None)
        if builder is None or candidate_generator is None:
            return {"available": False, "reason": "feature_builder_unavailable"}
        retrieval_scores = candidate_generator.score(user_id, [item_id], context)
        if int(item_id) not in retrieval_scores:
            return {"available": False, "reason": "item_not_in_candidate_catalogue"}
        frame = builder.transform(user_id, [item_id], retrieval_scores, context)
        values = shap.TreeExplainer(tree_model).shap_values(frame)
        array = np.asarray(values[0] if isinstance(values, list) else values)[0]
        return {
            "available": True,
            "values": {
                name: float(value) for name, value in zip(frame.columns, array, strict=True)
            },
        }
