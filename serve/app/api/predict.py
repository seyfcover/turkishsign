"""Inference endpoint: landmarks in, ranked signs out."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Request, status

from app.api.deps import DbSession, Registry
from app.core import labels as label_table
from app.core.config import settings
from app.db.models import ModelPrediction, Prediction
from app.ml.preprocess import process_landmarks
from app.schemas import ModelResult, PredictionRequest, PredictionResponse, ScoredLabel

logger = logging.getLogger(__name__)

router = APIRouter(tags=["prediction"])


def _scored(class_id: int, prob: float) -> ScoredLabel:
    return ScoredLabel(
        label=class_id,
        prob=prob,
        label_tr=label_table.label_tr(class_id),
        label_en=label_table.label_en(class_id),
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Recognise a sign from landmarks",
    responses={
        400: {"description": "Malformed landmark payload"},
        503: {"description": "No model could produce a prediction"},
    },
)
async def predict(
    payload: PredictionRequest,
    request: Request,
    registry: Registry,
    db: DbSession,
    x_session_id: Annotated[str | None, Header(alias="X-Session-ID")] = None,
    x_client_ip: Annotated[str | None, Header(alias="X-Client-IP")] = None,
    user_agent: Annotated[str | None, Header()] = None,
) -> PredictionResponse:
    """Run the landmark sequence through every loaded model and average them.

    The features are computed once, from the reference model's ``target_len``
    and ``include_mask``, and shared across the ensemble. The request and all
    per-model outputs are persisted so the returned ``prediction_id`` can later
    be rated through the feedback endpoints.
    """
    reference = registry.reference
    assert reference is not None  # guaranteed by the Registry dependency

    try:
        features, miss_ratio = process_landmarks(
            payload.landmarks,
            target_len=reference.target_len,
            include_mask=reference.include_mask,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        result = registry.predict(features, miss_ratio, settings.top_k)
    except RuntimeError as exc:
        logger.error("ensemble produced no prediction: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc

    top1_label, top1_prob = result.top_k[0]
    miss_percent = result.miss_ratio * 100.0

    record = Prediction(
        ensemble_top1_label=top1_label,
        ensemble_top1_prob=top1_prob,
        ensemble_top5=[{"label": c, "prob": p} for c, p in result.top_k],
        num_frames=len(payload.landmarks),
        miss_percent=miss_percent,
        num_models_used=result.num_models_used,
        user_intended_label=payload.user_intended_label,
        session_id=x_session_id,
        client_ip=x_client_ip or (request.client.host if request.client else None),
        user_agent=user_agent[:256] if user_agent else None,
    )
    db.add(record)
    await db.flush()  # assigns record.id

    models: dict[str, ModelResult] = {}
    for member in result.per_model:
        if member.error is not None:
            db.add(
                ModelPrediction(
                    prediction_id=record.id,
                    model_name=member.name,
                    top1_label=-1,
                    top1_prob=0.0,
                    top5=[],
                    has_error=True,
                    error_message=member.error,
                )
            )
            models[member.name] = ModelResult(error=member.error)
            continue

        member_top1_label, member_top1_prob = member.top_k[0]
        db.add(
            ModelPrediction(
                prediction_id=record.id,
                model_name=member.name,
                top1_label=member_top1_label,
                top1_prob=member_top1_prob,
                top5=[{"label": c, "prob": p} for c, p in member.top_k],
                has_error=False,
            )
        )
        models[member.name] = ModelResult(
            top1=_scored(member_top1_label, member_top1_prob),
            top5=[_scored(c, p) for c, p in member.top_k],
        )

    await db.commit()

    return PredictionResponse(
        prediction_id=record.id,
        top1=_scored(top1_label, top1_prob),
        top5=[_scored(c, p) for c, p in result.top_k],
        models=models,
        miss_percent=miss_percent,
        num_models_used=result.num_models_used,
    )
