"""The public API surface, assembled from the individual routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api import feedback, health, predict, predictions, stats

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(predict.router)
api_router.include_router(feedback.router)
api_router.include_router(predictions.router)
api_router.include_router(stats.router)

__all__ = ["api_router"]
