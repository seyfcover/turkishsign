"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.ml.registry import ModelRegistry


def get_registry(request: Request) -> ModelRegistry:
    """The process-wide registry, populated during application startup."""
    registry: ModelRegistry | None = getattr(request.app.state, "registry", None)
    if registry is None or not registry.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No models are loaded; the service cannot serve predictions.",
        )
    return registry


DbSession = Annotated[AsyncSession, Depends(get_db)]
Registry = Annotated[ModelRegistry, Depends(get_registry)]
