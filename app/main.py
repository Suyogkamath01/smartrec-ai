"""FastAPI application composition root for SmartRec AI."""

from __future__ import annotations

import asyncio
import hmac
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import generate_latest
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.routes import build_router
from app.services.container import ServiceContainer
from app.services.metrics import ERROR_COUNT, REQUEST_COUNT, REQUEST_LATENCY
from smartrec_ai import __version__
from smartrec_ai.config import default_config_path, load_config
from smartrec_ai.logging import configure_logging, get_logger
from smartrec_ai.paths import ProjectPaths

LOGGER = get_logger(__name__)
_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_PUBLIC_PATHS = {"/health", "/ready", "/metrics"}


class _RequestTooLargeError(Exception):
    """Raised when a streamed request exceeds the configured byte budget."""


def _request_id(request: Request) -> str:
    """Use a client trace id only when it is bounded and safe to log."""

    candidate = request.headers.get("X-Request-ID", "")
    return candidate if _REQUEST_ID_PATTERN.fullmatch(candidate) else str(uuid.uuid4())


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    return str(getattr(route, "path", request.url.path))


def create_app(config_path: Path | str | None = None) -> FastAPI:
    """Build a configured application with explicit service dependencies."""

    selected_path = Path(config_path) if config_path is not None else default_config_path()
    config = load_config(selected_path)
    configure_logging(
        config.project.log_level,
        json_logs=config.project.environment == "production",
    )
    paths = ProjectPaths.from_config(config, selected_path)
    paths.ensure_directories()
    services = ServiceContainer.build(config, paths)
    api_key = os.getenv(config.security.api_key_env_var)
    requires_api_key = config.security.require_api_key or config.project.environment == "production"
    if requires_api_key and not api_key:
        raise RuntimeError(
            f"{config.security.api_key_env_var} must be configured when API-key protection is enabled"
        )

    application = FastAPI(
        title="SmartRec AI",
        version=__version__,
        description=(
            "Research-oriented hybrid recommendation platform with versioned retrieval, "
            "ranking, explanations, and online event surfaces."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
    )
    application.state.config = config
    application.state.paths = paths
    application.state.services = services

    if config.api.cors_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=config.api.cors_origins,
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        )
    if config.security.trusted_hosts and config.security.trusted_hosts != ["*"]:
        application.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=config.security.trusted_hosts,
        )

    def _apply_response_headers(response: Response, request_id: str) -> Response:
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Model-Version"] = services.recommender.model_version
        if config.security.security_headers_enabled:
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
            if config.security.hsts_enabled:
                response.headers["Strict-Transport-Security"] = (
                    "max-age=31536000; includeSubDomains"
                )
        response.headers["Cache-Control"] = "no-store"
        return response

    @application.middleware("http")
    async def operational_guard(request: Request, call_next: Any) -> Response:
        request_id = _request_id(request)
        request.state.request_id = request_id
        if requires_api_key and request.url.path not in _PUBLIC_PATHS:
            supplied_key = request.headers.get("X-API-Key", "")
            if not hmac.compare_digest(supplied_key, api_key or ""):
                ERROR_COUNT.labels("unauthorized").inc()
                response = JSONResponse(
                    status_code=401,
                    content={"error": "authentication_required", "request_id": request_id},
                    headers={"WWW-Authenticate": "ApiKey"},
                )
                return _apply_response_headers(response, request_id)
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                too_large = int(content_length) > config.api.max_request_bytes
            except ValueError:
                too_large = True
            if too_large:
                ERROR_COUNT.labels("request_too_large").inc()
                return _apply_response_headers(
                    JSONResponse(
                        status_code=413,
                        content={
                            "error": "request_too_large",
                            "max_bytes": config.api.max_request_bytes,
                            "request_id": request_id,
                        },
                    ),
                    request_id,
                )
        client = request.client.host if request.client else "unknown"
        if not services.rate_limiter.allow(client):
            ERROR_COUNT.labels("rate_limited").inc()
            response = JSONResponse(
                status_code=429,
                content={"error": "rate_limit_exceeded", "request_id": request_id},
                headers={"Retry-After": "60"},
            )
            return _apply_response_headers(response, request_id)
        started = time.perf_counter()
        received_bytes = 0
        original_receive = request._receive

        async def limited_receive() -> Any:
            nonlocal received_bytes
            message = await original_receive()
            if message.get("type") == "http.request":
                received_bytes += len(message.get("body", b""))
                if received_bytes > config.api.max_request_bytes:
                    raise _RequestTooLargeError
            return message

        request._receive = limited_receive
        try:
            response = await asyncio.wait_for(
                call_next(request), timeout=config.api.request_timeout_ms / 1_000.0
            )
        except _RequestTooLargeError:
            ERROR_COUNT.labels("request_too_large").inc()
            response = JSONResponse(
                status_code=413,
                content={
                    "error": "request_too_large",
                    "max_bytes": config.api.max_request_bytes,
                    "request_id": request_id,
                },
            )
        except TimeoutError:
            ERROR_COUNT.labels("timeout").inc()
            response = JSONResponse(
                status_code=504,
                content={"error": "request_timeout", "request_id": request_id},
            )
        except Exception:
            ERROR_COUNT.labels("internal_error").inc()
            LOGGER.exception("api_request_failed", request_id=request_id, path=request.url.path)
            response = JSONResponse(
                status_code=500,
                content={"error": "internal_server_error", "request_id": request_id},
            )
        route = _route_label(request)
        elapsed_seconds = time.perf_counter() - started
        REQUEST_COUNT.labels(request.method, route, str(response.status_code)).inc()
        REQUEST_LATENCY.labels(request.method, route).observe(elapsed_seconds)
        services.monitoring.record_api_request(response.status_code, elapsed_seconds * 1_000.0)
        return _apply_response_headers(response, request_id)

    @application.exception_handler(RequestValidationError)
    async def validation_exception(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = str(getattr(request.state, "request_id", "unknown"))
        ERROR_COUNT.labels("validation").inc()
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": exc.errors(), "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )

    @application.exception_handler(HTTPException)
    async def http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        request_id = str(getattr(request.state, "request_id", "unknown"))
        ERROR_COUNT.labels(f"http_{exc.status_code}").inc()
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "request_rejected", "detail": exc.detail, "request_id": request_id},
            headers={"X-Request-ID": request_id, **(exc.headers or {})},
        )

    @application.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": config.project.name, "version": __version__}

    @application.get("/ready", tags=["system"])
    async def ready() -> dict[str, Any]:
        artifacts_ready = paths.is_ready()
        model_ready = services.recommender.fitted
        ready_state = artifacts_ready and model_ready
        return {
            "status": "ready" if ready_state else "not_ready",
            "artifacts_directory_ready": artifacts_ready,
            "model_ready": model_ready,
            "model_name": services.recommender.model_name,
            "model_version": services.recommender.model_version,
            "environment": config.project.environment,
            "shared_state_backend": config.storage.shared_state_backend,
            "streaming_backend": config.streaming.backend,
        }

    @application.get("/metrics", tags=["system"])
    async def metrics() -> Response:
        return Response(generate_latest(), media_type="text/plain; version=0.0.4")

    application.include_router(build_router())
    LOGGER.info(
        "api_application_created",
        config=str(selected_path.resolve()),
        model=services.recommender.model_name,
        model_version=services.recommender.model_version,
    )
    return application


app = create_app()
