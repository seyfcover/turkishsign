"""Read-only access to stored predictions."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import select

from app.api.deps import DbSession
from app.core import labels as label_table
from app.db.models import Prediction
from app.schemas import ModelResult, PredictionDetail, PredictionSummary, ScoredLabel

router = APIRouter(prefix="/predictions", tags=["prediction"])


def _scored(entry: dict) -> ScoredLabel:
    class_id = int(entry["label"])
    return ScoredLabel(
        label=class_id,
        prob=float(entry["prob"]),
        label_tr=label_table.label_tr(class_id),
        label_en=label_table.label_en(class_id),
    )


# Declared before ``/{prediction_id}`` so that "recent" is not parsed as an id.
@router.get("/recent", response_model=list[PredictionSummary], summary="Recent predictions")
async def recent_predictions(
    db: DbSession,
    limit: int = Query(default=10, ge=1, le=200),
) -> list[PredictionSummary]:
    """The newest predictions with their feedback status, newest first."""
    predictions = (
        await db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(limit))
    ).all()

    return [
        PredictionSummary(
            id=p.id,
            created_at=p.created_at,
            ensemble_top1_label=p.ensemble_top1_label,
            ensemble_top1_prob=p.ensemble_top1_prob,
            ensemble_top1_tr=label_table.label_tr(p.ensemble_top1_label),
            num_models_used=p.num_models_used,
            has_feedback=p.feedback is not None,
            feedback_is_correct=p.feedback.is_correct if p.feedback else None,
        )
        for p in predictions
    ]


@router.get(
    "/{prediction_id}",
    response_model=PredictionDetail,
    summary="One prediction with every model's output",
    responses={404: {"description": "Unknown prediction"}},
)
async def get_prediction(prediction_id: int, db: DbSession) -> PredictionDetail:
    prediction = await db.get(Prediction, prediction_id)
    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction {prediction_id} not found",
        )

    models: dict[str, ModelResult] = {}
    for member in prediction.model_predictions:
        if member.has_error:
            models[member.model_name] = ModelResult(error=member.error_message)
            continue
        models[member.model_name] = ModelResult(
            top1=_scored({"label": member.top1_label, "prob": member.top1_prob}),
            top5=[_scored(entry) for entry in (member.top5 or [])],
        )

    return PredictionDetail(
        id=prediction.id,
        created_at=prediction.created_at,
        ensemble_top1_label=prediction.ensemble_top1_label,
        ensemble_top1_prob=prediction.ensemble_top1_prob,
        ensemble_top1_tr=label_table.label_tr(prediction.ensemble_top1_label),
        ensemble_top1_en=label_table.label_en(prediction.ensemble_top1_label),
        ensemble_top5=prediction.ensemble_top5 or [],
        models=models,
        num_frames=prediction.num_frames,
        miss_percent=prediction.miss_percent,
        num_models_used=prediction.num_models_used,
        has_feedback=prediction.feedback is not None,
        feedback_is_correct=prediction.feedback.is_correct if prediction.feedback else None,
    )
