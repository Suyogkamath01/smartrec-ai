"""FastAPI dependency providers kept separate from route handlers."""

from __future__ import annotations

from fastapi import Request

from app.services.container import ServiceContainer


def get_services(request: Request) -> ServiceContainer:
    """Return the application-scoped service container."""

    return request.app.state.services


def get_request_id(request: Request) -> str:
    """Return the request id assigned by middleware."""

    return str(getattr(request.state, "request_id", "unknown"))
