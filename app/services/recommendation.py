"""Model loading, recommendation orchestration, caching, and explanations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.services.metrics import CACHE_COUNT, EVENT_COUNT, RECOMMENDATION_COUNT
from app.services.storage import (
    FeedbackRecord,
    InMemoryRepository,
    InteractionRecord,
    ItemRecord,
    RecommendationCache,
    UserRecord,
    utc_now,
)
from smartrec_ai.config import AppConfig
from smartrec_ai.explainability import ExplainabilityEngine
from smartrec_ai.logging import get_logger
from smartrec_ai.paths import ProjectPaths
from smartrec_ai.recommenders.base import BaseRecommender, Recommendation
from smartrec_ai.streaming.events import InteractionEvent
from smartrec_ai.tracking import ModelRegistry, dataset_fingerprint

LOGGER = get_logger(__name__)


def hmac_compare(left: str, right: str) -> bool:
    """Constant-time comparison for registry digests."""

    import hmac

    return hmac.compare_digest(left, right)


@dataclass(frozen=True, slots=True)
class RecommendationResult:
    """Internal result that preserves cache provenance."""

    recommendations: list[dict[str, Any]]
    cache_hit: bool


class ModelService:
    """Serve a versioned recommender behind a stable online contract.

    The preferred path loads the configured, offline-trained artifact.  A
    deterministic popularity model is fitted from the bounded sample when the
    artifact is absent, keeping the API runnable in a clean CPU environment.
    """

    def __init__(
        self,
        config: AppConfig,
        paths: ProjectPaths,
        repository: InMemoryRepository,
        cache: RecommendationCache,
    ) -> None:
        self.config = config
        self.paths = paths
        self.repository = repository
        self.cache = cache
        self.registry = ModelRegistry(paths.root / config.tracking.registry_path)
        self.explainer = ExplainabilityEngine()
        self.model, self.artifact_path = self._load_model()
        self.model_version = (
            config.api.model_version
            if self.artifact_path is not None
            else f"{self.model_name}-fallback-v1"
        )
        self._bootstrap_catalog()

    def _artifact_path(self) -> Path:
        configured = Path(self.config.api.model_artifact).expanduser()
        return configured if configured.is_absolute() else self.paths.root / configured

    def _load_model(self) -> tuple[BaseRecommender, Path | None]:
        artifact = self._artifact_path()
        if artifact.exists():
            try:
                self._verify_artifact_if_required(artifact)
                model = BaseRecommender.load(artifact)
                LOGGER.info(
                    "model_artifact_loaded",
                    model_name=getattr(model, "model_name", type(model).__name__),
                    artifact=str(artifact),
                )
                return model, artifact
            except RuntimeError as exc:
                if (
                    self.config.security.verify_model_checksum
                    or self.config.project.environment == "production"
                ):
                    raise
                LOGGER.warning("model_artifact_load_failed", artifact=str(artifact), error=str(exc))
            except (OSError, TypeError, ValueError) as exc:
                LOGGER.warning("model_artifact_load_failed", artifact=str(artifact), error=str(exc))
        model = self._fit_fallback_model()
        LOGGER.warning("model_fallback_active", model_name=model.model_name)
        return model, None

    def _verify_artifact_if_required(self, artifact: Path) -> None:
        """Require a registry checksum for production or explicitly strict serving."""

        strict = self.config.security.verify_model_checksum or (
            self.config.project.environment == "production"
        )
        if not strict:
            return
        resolved = artifact.resolve()
        entries = self.registry.list()
        matching = [
            entry
            for entry in entries
            if Path(str(entry.get("artifact", ""))).expanduser().resolve() == resolved
        ]
        if not matching:
            raise RuntimeError(f"Model artifact is not registered: {resolved}")
        expected = str(matching[-1].get("artifact_sha256", ""))
        actual = dataset_fingerprint(resolved)
        if not expected or not hmac_compare(expected, actual):
            raise RuntimeError(f"Model artifact checksum mismatch: {resolved}")

    def _training_frame(self) -> Any:
        import pandas as pd

        candidates = [
            self.paths.sample / self.config.dataset.name / "ratings.csv",
            self.paths.raw / self.config.dataset.name / "extracted" / "ml-25m" / "ratings.csv",
        ]
        for path in candidates:
            if path.exists():
                return pd.read_csv(path, nrows=100_000)
        return pd.DataFrame(
            {
                "userId": [1, 1, 2, 2, 3, 3],
                "movieId": [1, 2, 2, 3, 3, 4],
                "rating": [5.0, 4.0, 5.0, 4.0, 4.0, 5.0],
                "timestamp": [1, 2, 3, 4, 5, 6],
            }
        )

    def _fit_fallback_model(self) -> BaseRecommender:
        from smartrec_ai.recommenders.baselines import PopularityRecommender

        return PopularityRecommender().fit(self._training_frame())

    def _metadata_path(self) -> Path | None:
        sample = self.paths.sample / self.config.dataset.name / "movies.csv"
        if sample.exists():
            return sample
        raw = self.paths.raw / self.config.dataset.name / "extracted" / "ml-25m" / "movies.csv"
        return raw if raw.exists() else None

    def _bootstrap_catalog(self) -> None:
        item_ids = getattr(self.model, "item_ids", [])
        self.repository.bootstrap_catalog(item_ids, self._metadata_path())

    @property
    def model_name(self) -> str:
        return str(getattr(self.model, "model_name", type(self.model).__name__))

    @property
    def fitted(self) -> bool:
        return bool(getattr(self.model, "is_fitted", False))

    def model_info(self) -> dict[str, Any]:
        return {
            "name": self.model_name,
            "version": self.model_version,
            "active": True,
            "artifact": (
                str(self.artifact_path.relative_to(self.paths.root))
                if self.artifact_path is not None
                and self.artifact_path.is_relative_to(self.paths.root)
                else str(self.artifact_path) if self.artifact_path is not None else None
            ),
            "fitted": self.fitted,
        }

    def available_models(self) -> list[dict[str, Any]]:
        """Discover registry entries and local artifacts without loading every model."""

        artifacts = sorted(self.paths.models.rglob("*.pkl")) if self.paths.models.exists() else []
        result: list[dict[str, Any]] = [self.model_info()]
        known = {str(self.artifact_path.resolve()) if self.artifact_path else ""}
        try:
            registered = self.registry.list()
        except (OSError, TypeError, ValueError) as exc:
            LOGGER.warning("model_registry_read_failed", error=str(exc))
            registered = []
        for entry in registered:
            artifact = Path(str(entry.get("artifact", ""))).expanduser()
            if not artifact.is_absolute():
                artifact = self.paths.root / artifact
            artifact = artifact.resolve()
            known.add(str(artifact))
            result.append(
                {
                    "name": str(entry.get("name", "registered-model")),
                    "version": str(entry.get("version", "unknown")),
                    "active": False,
                    "artifact": (
                        str(artifact.relative_to(self.paths.root))
                        if artifact.is_relative_to(self.paths.root)
                        else str(artifact)
                    ),
                    "fitted": artifact.is_file(),
                }
            )
        for artifact in artifacts:
            if str(artifact.resolve()) in known:
                continue
            result.append(
                {
                    "name": artifact.stem,
                    "version": f"artifact-{artifact.stat().st_mtime_ns}",
                    "active": False,
                    "artifact": str(artifact.relative_to(self.paths.root)),
                    "fitted": True,
                }
            )
        return result

    def _context(
        self,
        context: dict[str, Any] | None,
        session_id: str | None = None,
        diversity_lambda: float | None = None,
    ) -> dict[str, Any]:
        value = dict(context or {})
        if session_id is not None:
            value["session_id"] = session_id
            value["session_item_ids"] = self.repository.session_history(session_id)
            value["session_length"] = len(value["session_item_ids"])
        if diversity_lambda is not None:
            value["diversity_lambda"] = diversity_lambda
        return value

    @staticmethod
    def _cache_key(
        prefix: str,
        identifier: int | str,
        k: int,
        context: dict[str, Any],
        exclude_item_ids: set[int],
    ) -> str:
        context_json = json.dumps(context, sort_keys=True, default=str, separators=(",", ":"))
        return (
            f"{prefix}:{identifier}:k={k}:context={context_json}:exclude={sorted(exclude_item_ids)}"
        )

    def _model_recommend(
        self,
        user_id: int,
        k: int,
        context: dict[str, Any],
        exclude_item_ids: set[int],
        session_id: str | None = None,
    ) -> list[Recommendation]:
        # Contextual category requests need a wider candidate pool before the
        # serving layer applies the explicit category constraint. Without this,
        # a sequential model can return a globally popular list that contains
        # too few items from the requested category.
        candidate_k = k
        if context.get("current_genres"):
            candidate_k = max(k, int(getattr(self.model, "candidate_pool", 50)))
        if session_id and hasattr(self.model, "recommend_session"):
            recommender = self.model.recommend_session
            return recommender(
                session_id,
                k=candidate_k,
                context=context,
                exclude_item_ids=exclude_item_ids,
            )
        return self.model.recommend(
            user_id,
            k=candidate_k,
            context=context,
            exclude_item_ids=exclude_item_ids,
        )

    def _apply_contextual_constraints(
        self,
        recommendations: list[Recommendation],
        context: dict[str, Any],
        k: int,
    ) -> list[Recommendation]:
        """Apply explicit, explainable catalogue constraints at serving time."""

        requested_genres = {
            str(value).strip().lower()
            for value in context.get("current_genres", [])
            if str(value).strip()
        }
        if not requested_genres:
            return recommendations[:k]
        matching: list[Recommendation] = []
        for recommendation in recommendations:
            item = self.repository.get_item(recommendation.item_id)
            if item is not None and requested_genres & set(item.genres):
                matching.append(recommendation)
        # A safe fallback preserves a useful list if a very narrow category has
        # no catalogue matches in a small/demo dataset.
        return (matching or recommendations)[:k]

    def _explanation(self, user_id: int, item_id: int, context: dict[str, Any]) -> dict[str, Any]:
        item = self.repository.get_item(item_id)
        try:
            raw = dict(self.explainer.explain(self.model, user_id, item_id, context))
        except (RuntimeError, KeyError, ValueError, IndexError) as exc:
            LOGGER.warning(
                "model_explanation_failed", user_id=user_id, item_id=item_id, error=str(exc)
            )
            raw = {
                "model": self.model_name,
                "user_id": user_id,
                "item_id": item_id,
                "reason": "The item is ranked by the active recommendation model.",
            }
        contributions = raw.get("rerank_contributions", {})
        contribution_score = (
            contributions.get("rerank_score") if isinstance(contributions, dict) else None
        )
        evidence: dict[str, Any] = {
            "model": raw.get("model", self.model_name),
            "item": {
                "item_id": item_id,
                "title": item.title if item else None,
                "genres": list(item.genres) if item else [],
            },
            "user_history_item_ids": self.repository.user_history(user_id)[-10:],
        }
        for key in (
            "primary_signal",
            "signal_contributions",
            "base_explanation",
            "recent_sequence",
            "last_item_id",
            "first_order_probability",
            "second_order_probability",
            "transition_count",
            "diversity_parameters",
            "rerank_contributions",
        ):
            if key in raw:
                evidence[key] = raw[key]
        return {
            "primary_reason": str(raw.get("reason", "Recommended by the active model.")),
            "supporting_evidence": evidence,
            "contribution_score": (
                float(contribution_score) if contribution_score is not None else None
            ),
            "raw_model_explanation": raw,
        }

    def _format_recommendations(
        self,
        user_id: int,
        recommendations: list[Recommendation],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        values: list[dict[str, Any]] = []
        for rank, recommendation in enumerate(recommendations, start=1):
            item = self.repository.get_item(recommendation.item_id)
            values.append(
                {
                    "item_id": int(recommendation.item_id),
                    "rank": rank,
                    "score": float(recommendation.score),
                    "title": item.title if item else None,
                    "genres": list(item.genres) if item else [],
                    "explanation": self._explanation(user_id, recommendation.item_id, context),
                }
            )
        return values

    def recommend(
        self,
        user_id: int,
        k: int,
        context: dict[str, Any] | None = None,
        session_id: str | None = None,
        exclude_item_ids: set[int] | None = None,
    ) -> RecommendationResult:
        """Return cached or freshly generated personalised recommendations."""

        effective_context = self._context(context, session_id=session_id)
        excluded = set(exclude_item_ids or set()) | set(self.repository.user_history(user_id))
        if session_id:
            excluded.update(self.repository.session_history(session_id))
        key = self._cache_key(
            "session" if session_id else "user",
            session_id or user_id,
            k,
            effective_context,
            excluded,
        )
        cached = self.cache.get(key)
        if cached is not None:
            CACHE_COUNT.labels("hit").inc()
            return RecommendationResult(cached, True)
        CACHE_COUNT.labels("miss").inc()
        recommendations = self._model_recommend(user_id, k, effective_context, excluded, session_id)
        recommendations = self._apply_contextual_constraints(recommendations, effective_context, k)
        formatted = self._format_recommendations(user_id, recommendations, effective_context)
        self.cache.set(key, formatted)
        RECOMMENDATION_COUNT.labels(
            "session" if session_id else "personalised", self.model_name
        ).inc()
        return RecommendationResult(formatted, False)

    def trending(self, k: int, category: str | None = None) -> list[dict[str, Any]]:
        """Return a popularity/trend surface over the registered catalogue."""

        candidates = self.repository.items()
        if category:
            normalized = category.strip().lower()
            candidates = [item for item in candidates if normalized in item.genres]
        scored = [
            (item, self.repository.interaction_count_for_item(item.item_id)) for item in candidates
        ]
        if not any(score for _, score in scored):
            model_scores = self.model.score(-1, [item.item_id for item, _ in scored])
            scored = [
                (item, int(model_scores.get(item.item_id, 0.0) * 1_000_000)) for item, _ in scored
            ]
        scored.sort(key=lambda pair: (-pair[1], pair[0].item_id))
        return [
            {
                "item_id": item.item_id,
                "rank": rank,
                "score": float(score),
                "title": item.title,
                "genres": list(item.genres),
                "explanation": {
                    "primary_reason": "Recommended because it is currently popular in the catalogue.",
                    "supporting_evidence": {
                        "observed_interaction_count": score,
                        "category_filter": category,
                    },
                    "contribution_score": float(score),
                    "raw_model_explanation": {"signal": "live_interaction_count"},
                },
            }
            for rank, (item, score) in enumerate(scored[:k], start=1)
        ]

    def similar_items(self, item_id: int, k: int) -> list[dict[str, Any]]:
        """Use model-native semantic neighbours when available, otherwise a metadata fallback."""

        similar = getattr(self.model, "similar_items", None)
        if callable(similar):
            raw = similar(int(item_id), k=k)
            recommendations = [
                (
                    recommendation
                    if isinstance(recommendation, Recommendation)
                    else Recommendation(*recommendation)
                )
                for recommendation in raw
            ]
        else:
            source = self.repository.get_item(item_id)
            source_genres = set(source.genres) if source else set()
            candidates = [item for item in self.repository.items() if item.item_id != int(item_id)]
            scored = [
                (
                    item,
                    len(source_genres & set(item.genres))
                    / max(len(source_genres | set(item.genres)), 1),
                )
                for item in candidates
            ]
            scored.sort(key=lambda pair: (-pair[1], pair[0].item_id))
            recommendations = [Recommendation(item.item_id, score) for item, score in scored[:k]]
        return self._format_recommendations(-1, recommendations, {})

    def explain(self, user_id: int, item_id: int) -> dict[str, Any]:
        return self._explanation(user_id, item_id, {})

    def create_user(
        self, user_id: int | None, genres: list[str], onboarding: list[int]
    ) -> UserRecord:
        resolved_id = user_id
        if resolved_id is None:
            known_users = getattr(self.model, "user_history", {})
            resolved_id = max((int(value) for value in known_users), default=0) + 1
            while self.repository.get_user(resolved_id) is not None:
                resolved_id += 1
        return self.repository.register_user(resolved_id, genres, onboarding)

    def create_item(
        self, item_id: int, title: str, genres: list[str], text: str | None
    ) -> ItemRecord:
        record = self.repository.upsert_item(item_id, title, genres, text)
        self.cache.invalidate_user(-1)
        return record

    def record_interaction(self, payload: Any) -> InteractionRecord:
        event = InteractionEvent(
            event_id=str(uuid4()),
            user_id=payload.user_id,
            item_id=payload.item_id,
            event_type=payload.event_type,
            timestamp=payload.timestamp or utc_now(),
            session_id=payload.session_id,
            rating=payload.rating,
            watch_time_seconds=payload.watch_time_seconds,
            context=payload.context,
            source="api",
        )
        return self.apply_stream_event(event)

    def apply_stream_event(self, event: InteractionEvent) -> InteractionRecord:
        """Apply one canonical event idempotently to online state and caches."""

        record = self.repository.record_interaction(
            user_id=event.user_id,
            item_id=event.item_id,
            event_type=event.event_type,
            timestamp=event.timestamp.astimezone(UTC),
            session_id=event.session_id,
            rating=event.rating,
            watch_time_seconds=event.watch_time_seconds,
            context=event.context,
            event_id=event.event_id,
        )
        self.cache.invalidate_user(event.user_id)
        if event.session_id:
            self.cache.invalidate_session(event.session_id)
        update_session = getattr(self.model, "update_session", None)
        if callable(update_session) and event.session_id:
            try:
                update_session(event.session_id, event.item_id)
            except (RuntimeError, ValueError):
                LOGGER.warning("model_session_update_failed", session_id=event.session_id)
        EVENT_COUNT.labels("interaction", event.event_type).inc()
        return record

    def record_feedback(self, payload: Any) -> FeedbackRecord:
        feedback = self.repository.record_feedback(
            payload.user_id,
            payload.item_id,
            payload.feedback_type,
            payload.value,
            payload.session_id,
        )
        self.cache.invalidate_user(payload.user_id)
        if payload.session_id:
            self.cache.invalidate_session(payload.session_id)
        EVENT_COUNT.labels("feedback", payload.feedback_type).inc()
        return feedback

    def summary(self) -> dict[str, Any]:
        cache = self.cache.stats()
        return {
            **self.repository.snapshot(),
            "cache_hits": int(cache["hits"]),
            "cache_misses": int(cache["misses"]),
            "cache_hit_rate": float(cache["hit_rate"]),
            "model_name": self.model_name,
            "model_version": self.model_version,
        }
