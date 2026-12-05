"""Liveness, model inventory and the sign label table."""

from __future__ import annotations

from fastapi import APIRouter, Request
from sqlalchemy import text

from app.api.deps import DbSession
from app.core import labels as label_table
from app.core.config import settings
from app.schemas import HealthResponse, LabelInfo, LabelListResponse

router = APIRouter(tags=["meta"])


@router.get("/health", response_model=HealthResponse, summary="Service health")
async def health(request: Request, db: DbSession) -> HealthResponse:
    """Report model and database readiness.

    Always returns ``200`` so that a container probe can distinguish "process
    is alive" from "fully ready"; read ``status`` to tell the two apart.
    """
    registry = getattr(request.app.state, "registry", None)
    described = (
        registry.describe()
        if registry
        else {
            "device": "unknown",
            "models_loaded": 0,
            "model_names": [],
            "models": [],
            "failed": [],
            "input_dim": 300,
            "num_classes": settings.num_classes,
            "target_len": 50,
            "include_mask": True,
        }
    )

    try:
        await db.execute(text("SELECT 1"))
        database = "up"
    except Exception:
        database = "down"

    healthy = described["models_loaded"] > 0 and database == "up"
    return HealthResponse(
        status="ok" if healthy else "degraded",
        version=settings.version,
        database=database,
        **described,
    )


@router.get("/labels", response_model=LabelListResponse, summary="The 226 sign labels")
async def get_labels() -> LabelListResponse:
    """Class index to Turkish and English sign name.

    Lets a client render predictions without hard-coding the vocabulary.
    """
    table = label_table.all_labels()
    return LabelListResponse(
        count=len(table),
        labels=[
            LabelInfo(label=item.class_id, tr=item.tr, en=item.en)
            for item in sorted(table.values(), key=lambda s: s.class_id)
        ],
    )
