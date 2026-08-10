"""Domain routes for recommendation, catalogue, and feedback surfaces."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status

from app.dependencies.providers import get_request_id, get_services
from app.schemas.api import (
    ExplanationPayload,
    ExplanationResponse,
    FeedbackCreate,
    InteractionCreate,
    InteractionResponse,
    ItemCreate,
    ItemResponse,
    MetricsSummary,
    ModelInfo,
    ModelsResponse,
    MonitoringDriftResponse,
    MonitoringSnapshotResponse,
    RecommendationItem,
    RecommendationResponse,
    SessionRecommendationResponse,
    StreamProcessResponse,
    StreamStatusResponse,
    UserCreate,
    UserResponse,
)
from app.services.container import ServiceContainer


def _bounded_k(request: Request, value: int | None) -> int:
    config = request.app.state.config
    k = value if value is not None else config.api.default_k
    if k > config.api.max_k:
        raise HTTPException(
            status_code=422,
            detail={"error": "k_exceeds_maximum", "max_k": config.api.max_k},
        )
    return k


def _context(
    device: str | None,
    category: str | None,
    hour: int | None,
    day_of_week: int | None,
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if device:
        values["device"] = device.strip().lower()
    if category:
        values["current_genres"] = [category.strip().lower()]
    if hour is not None:
        values["hour"] = hour
    if day_of_week is not None:
        values["day_of_week"] = day_of_week
    return values


def _record_recommendation_exposure(services: ServiceContainer, values: list[Any]) -> None:
    """Send returned item ids to the bounded health monitor."""

    services.monitoring.record_recommendations(
        [int(value.get("item_id")) for value in values if value.get("item_id") is not None],
        valid_item_ids={
            int(item_id) for item_id in getattr(services.recommender.model, "item_ids", [])
        },
    )


def _recommendation_response(
    request_id: str,
    result: Any,
    model_version: str,
    user_id: int | None,
) -> RecommendationResponse:
    return RecommendationResponse(
        request_id=request_id,
        user_id=user_id,
        recommendations=[
            RecommendationItem.model_validate(value) for value in result.recommendations
        ],
        model_version=model_version,
        generated_at=datetime.now(UTC),
        cache_hit=result.cache_hit,
    )


def build_router() -> APIRouter:
    """Create the versionless v1 router used by the application composition root."""

    router = APIRouter()

    @router.post(
        "/users",
        response_model=UserResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["catalogue"],
    )
    async def create_user(
        payload: UserCreate, services: ServiceContainer = Depends(get_services)
    ) -> UserResponse:
        try:
            user = services.recommender.create_user(
                payload.user_id, payload.preferred_genres, payload.onboarding_item_ids
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
        return UserResponse(
            user_id=user.user_id,
            preferred_genres=list(user.preferred_genres),
            created_at=user.created_at,
        )

    @router.post(
        "/items",
        response_model=ItemResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["catalogue"],
    )
    async def create_item(
        payload: ItemCreate, services: ServiceContainer = Depends(get_services)
    ) -> ItemResponse:
        try:
            item = services.recommender.create_item(
                payload.item_id, payload.title, payload.genres, payload.text
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc
        return ItemResponse(
            item_id=item.item_id,
            title=item.title,
            genres=list(item.genres),
            text=item.text,
            created_at=item.created_at,
        )

    @router.post(
        "/interactions",
        response_model=InteractionResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["events"],
    )
    async def create_interaction(
        payload: InteractionCreate,
        services: ServiceContainer = Depends(get_services),
    ) -> InteractionResponse:
        try:
            event = services.streaming.ingest(payload)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        return InteractionResponse(
            event_id=event.event_id,
            accepted=True,
            user_id=event.user_id,
            item_id=event.item_id,
            event_type=event.event_type,  # type: ignore[arg-type]
            recorded_at=event.timestamp,
        )

    @router.get(
        "/recommendations/session/{session_id}",
        response_model=SessionRecommendationResponse,
        tags=["recommendations"],
    )
    async def session_recommendations(
        request: Request,
        session_id: str = Path(min_length=1, max_length=128),
        k: int | None = Query(default=None, ge=1),
        device: str | None = Query(default=None, max_length=64),
        category: str | None = Query(default=None, max_length=100),
        hour: int | None = Query(default=None, ge=0, le=23),
        day_of_week: int | None = Query(default=None, ge=0, le=6),
        diversity_lambda: float | None = Query(default=None, ge=0, le=1),
        services: ServiceContainer = Depends(get_services),
    ) -> SessionRecommendationResponse:
        effective_k = _bounded_k(request, k)
        context = _context(device, category, hour, day_of_week)
        if diversity_lambda is not None:
            context["diversity_lambda"] = diversity_lambda
        result = services.recommender.recommend(
            user_id=-1,
            k=effective_k,
            context=context,
            session_id=session_id,
        )
        _record_recommendation_exposure(services, result.recommendations)
        return SessionRecommendationResponse(
            request_id=get_request_id(request),
            session_id=session_id,
            recommendations=[
                RecommendationItem.model_validate(value) for value in result.recommendations
            ],
            model_version=services.recommender.model_version,
            generated_at=datetime.now(UTC),
            cache_hit=result.cache_hit,
        )

    @router.get(
        "/recommendations/{user_id}",
        response_model=RecommendationResponse,
        tags=["recommendations"],
    )
    async def recommendations(
        request: Request,
        user_id: int = Path(gt=0),
        k: int | None = Query(default=None, ge=1),
        session_id: str | None = Query(default=None, min_length=1, max_length=128),
        device: str | None = Query(default=None, max_length=64),
        category: str | None = Query(default=None, max_length=100),
        hour: int | None = Query(default=None, ge=0, le=23),
        day_of_week: int | None = Query(default=None, ge=0, le=6),
        diversity_lambda: float | None = Query(default=None, ge=0, le=1),
        exclude_item_ids: list[int] | None = Query(default=None, min_length=0),
        services: ServiceContainer = Depends(get_services),
    ) -> RecommendationResponse:
        effective_k = _bounded_k(request, k)
        context = _context(device, category, hour, day_of_week)
        if diversity_lambda is not None:
            context["diversity_lambda"] = diversity_lambda
        result = services.recommender.recommend(
            user_id=user_id,
            k=effective_k,
            context=context,
            session_id=session_id,
            exclude_item_ids={int(item_id) for item_id in (exclude_item_ids or []) if item_id > 0},
        )
        _record_recommendation_exposure(services, result.recommendations)
        return _recommendation_response(
            get_request_id(request), result, services.recommender.model_version, user_id
        )

    @router.get(
        "/similar-items/{item_id}", response_model=RecommendationResponse, tags=["recommendations"]
    )
    async def similar_items(
        request: Request,
        item_id: int = Path(gt=0),
        k: int | None = Query(default=None, ge=1),
        services: ServiceContainer = Depends(get_services),
    ) -> RecommendationResponse:
        recommendations = services.recommender.similar_items(item_id, _bounded_k(request, k))
        _record_recommendation_exposure(services, recommendations)
        return RecommendationResponse(
            request_id=get_request_id(request),
            user_id=None,
            recommendations=[RecommendationItem.model_validate(value) for value in recommendations],
            model_version=services.recommender.model_version,
            generated_at=datetime.now(UTC),
            cache_hit=False,
        )

    @router.get(
        "/explanations/{user_id}/{item_id}",
        response_model=ExplanationResponse,
        tags=["explainability"],
    )
    async def explanation(
        request: Request,
        user_id: int = Path(gt=0),
        item_id: int = Path(gt=0),
        services: ServiceContainer = Depends(get_services),
    ) -> ExplanationResponse:
        return ExplanationResponse(
            request_id=get_request_id(request),
            user_id=user_id,
            item_id=item_id,
            model_version=services.recommender.model_version,
            explanation=ExplanationPayload.model_validate(
                services.recommender.explain(user_id, item_id)
            ),
        )

    @router.get("/trending", response_model=RecommendationResponse, tags=["recommendations"])
    async def trending(
        request: Request,
        k: int | None = Query(default=None, ge=1),
        category: str | None = Query(default=None, max_length=100),
        services: ServiceContainer = Depends(get_services),
    ) -> RecommendationResponse:
        values = services.recommender.trending(_bounded_k(request, k), category)
        _record_recommendation_exposure(services, values)
        return RecommendationResponse(
            request_id=get_request_id(request),
            user_id=None,
            recommendations=[RecommendationItem.model_validate(value) for value in values],
            model_version=services.recommender.model_version,
            generated_at=datetime.now(UTC),
            cache_hit=False,
        )

    @router.post("/feedback", status_code=status.HTTP_201_CREATED, tags=["events"])
    async def feedback(
        payload: FeedbackCreate,
        services: ServiceContainer = Depends(get_services),
    ) -> dict[str, Any]:
        try:
            event = services.recommender.record_feedback(payload)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        return {
            "feedback_id": event.feedback_id,
            "accepted": True,
            "recorded_at": event.recorded_at,
        }

    @router.get("/models", response_model=ModelsResponse, tags=["system"])
    async def models(
        request: Request,
        services: ServiceContainer = Depends(get_services),
    ) -> ModelsResponse:
        return ModelsResponse(
            request_id=get_request_id(request),
            active_model=ModelInfo.model_validate(services.recommender.model_info()),
            available_models=[
                ModelInfo.model_validate(value) for value in services.recommender.available_models()
            ],
        )

    @router.get("/metrics/summary", response_model=MetricsSummary, tags=["system"])
    async def metrics_summary(
        request: Request,
        services: ServiceContainer = Depends(get_services),
    ) -> MetricsSummary:
        return MetricsSummary(request_id=get_request_id(request), **services.recommender.summary())

    @router.get(
        "/monitoring/snapshot",
        response_model=MonitoringSnapshotResponse,
        tags=["monitoring"],
    )
    async def monitoring_snapshot(
        request: Request,
        services: ServiceContainer = Depends(get_services),
    ) -> MonitoringSnapshotResponse:
        return MonitoringSnapshotResponse(
            request_id=get_request_id(request), snapshot=services.monitoring.snapshot()
        )

    @router.get(
        "/monitoring/drift",
        response_model=MonitoringDriftResponse,
        tags=["monitoring"],
    )
    async def monitoring_drift(
        request: Request,
        services: ServiceContainer = Depends(get_services),
    ) -> MonitoringDriftResponse:
        return MonitoringDriftResponse(
            request_id=get_request_id(request), report=services.monitoring.drift_snapshot()
        )

    @router.get("/stream/status", response_model=StreamStatusResponse, tags=["streaming"])
    async def stream_status(
        request: Request,
        services: ServiceContainer = Depends(get_services),
    ) -> StreamStatusResponse:
        return StreamStatusResponse(
            request_id=get_request_id(request), **services.streaming.status()
        )

    @router.post("/stream/process", response_model=StreamProcessResponse, tags=["streaming"])
    async def process_stream(
        request: Request,
        max_batches: int = Query(default=1_000, ge=1, le=10_000),
        services: ServiceContainer = Depends(get_services),
    ) -> StreamProcessResponse:
        batch = services.streaming.process_pending(max_batches=max_batches)
        return StreamProcessResponse(
            request_id=get_request_id(request),
            processed=len(batch.processed),
            retried=len(batch.retried),
            dead_lettered=len(batch.dead_lettered),
            errors=list(batch.errors),
        )

    return router
