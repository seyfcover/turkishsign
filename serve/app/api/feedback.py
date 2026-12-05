"""Feedback endpoints: how users rate what the ensemble predicted.

This is the mechanism behind the released feedback tables, so the write paths
reject duplicates instead of overwriting: one verdict per prediction, one
verdict per model per prediction.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from app.api.deps import DbSession
from app.db.models import Feedback, ModelFeedback, ModelPrediction, Prediction
from app.schemas import (
    DetailedFeedbackRequest,
    DetailedFeedbackResponse,
    FeedbackCreate,
    FeedbackResponse,
)

router = APIRouter(tags=["feedback"])


async def _require_prediction(db: DbSession, prediction_id: int) -> Prediction:
    prediction = await db.get(Prediction, prediction_id)
    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction {prediction_id} not found",
        )
    return prediction


async def _reject_duplicate(db: DbSession, prediction_id: int) -> None:
    existing = await db.scalar(select(Feedback.id).where(Feedback.prediction_id == prediction_id))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Feedback for prediction {prediction_id} already exists",
        )


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Rate an ensemble prediction",
    responses={
        404: {"description": "Unknown prediction"},
        409: {"description": "This prediction was already rated"},
    },
)
async def create_feedback(payload: FeedbackCreate, db: DbSession) -> FeedbackResponse:
    """Record whether the ensemble's top-1 prediction was right.

    When it was wrong, ``correct_label`` carries the sign the user actually
    made; that is what makes the confusion-pair analysis possible.
    """
    await _require_prediction(db, payload.prediction_id)
    await _reject_duplicate(db, payload.prediction_id)

    feedback = Feedback(**payload.model_dump())
    db.add(feedback)
    await db.commit()
    await db.refresh(feedback)
    return FeedbackResponse.model_validate(feedback)


@router.post(
    "/feedback/detailed",
    response_model=DetailedFeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Rate the ensemble and every member at once",
    responses={
        400: {"description": "A named model did not take part in this prediction"},
        404: {"description": "Unknown prediction"},
        409: {"description": "This prediction was already rated"},
    },
)
async def create_detailed_feedback(
    payload: DetailedFeedbackRequest, db: DbSession
) -> DetailedFeedbackResponse:
    """Record one verdict per model plus the ensemble verdict, atomically.

    Either every row is written or none is, so a partially rated prediction can
    never enter the dataset.
    """
    await _require_prediction(db, payload.prediction_id)
    await _reject_duplicate(db, payload.prediction_id)

    participants = set(
        (
            await db.scalars(
                select(ModelPrediction.model_name).where(
                    ModelPrediction.prediction_id == payload.prediction_id
                )
            )
        ).all()
    )
    unknown = {fb.model_name for fb in payload.model_feedbacks} - participants
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Models {sorted(unknown)} did not take part in prediction {payload.prediction_id}"
            ),
        )

    ensemble = Feedback(**payload.ensemble_feedback.model_dump())
    ensemble.prediction_id = payload.prediction_id
    db.add(ensemble)

    for member in payload.model_feedbacks:
        db.add(ModelFeedback(prediction_id=payload.prediction_id, **member.model_dump()))

    await db.commit()
    await db.refresh(ensemble)
    return DetailedFeedbackResponse(
        ensemble_feedback_id=ensemble.id,
        model_feedbacks_count=len(payload.model_feedbacks),
    )


@router.get(
    "/feedback/{prediction_id}",
    response_model=FeedbackResponse,
    summary="Read the verdict on a prediction",
    responses={404: {"description": "This prediction has no feedback"}},
)
async def get_feedback(prediction_id: int, db: DbSession) -> FeedbackResponse:
    feedback = await db.scalar(select(Feedback).where(Feedback.prediction_id == prediction_id))
    if feedback is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No feedback recorded for prediction {prediction_id}",
        )
    return FeedbackResponse.model_validate(feedback)
