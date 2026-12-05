"""Request and response models for the public API."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Confidence = Literal["very_sure", "sure", "unsure"]


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------


class PredictionRequest(BaseModel):
    """A recorded sign, as MediaPipe Holistic landmarks.

    One frame is 75 points (33 pose + 21 + 21 hand) of ``[x, y, z]``. A
    coordinate may be ``null`` where the landmark was not localised.
    """

    landmarks: Annotated[
        list[list[list[float | None]]],
        Field(
            min_length=1,
            description="Frames of 75 landmarks of 3 coordinates each.",
            examples=[[[[0.5, 0.5, 0.0]] * 75]],
        ),
    ]
    #: Sign the user selected in the UI before recording, when known. Lets the
    #: field study compare intent against prediction.
    user_intended_label: int | None = Field(default=None, ge=0)


class ScoredLabel(BaseModel):
    """One ranked class with its probability and human-readable names."""

    label: int
    prob: float
    label_tr: str | None = None
    label_en: str | None = None


class ModelResult(BaseModel):
    """What a single ensemble member predicted, or why it could not."""

    top1: ScoredLabel | None = None
    top5: list[ScoredLabel] | None = None
    error: str | None = None


class PredictionResponse(BaseModel):
    #: Pass this back to ``POST /api/feedback`` to rate the prediction.
    prediction_id: int
    top1: ScoredLabel
    top5: list[ScoredLabel]
    #: Keyed by model name, so clients can show per-model agreement.
    models: dict[str, ModelResult]
    #: Share of landmarks MediaPipe could not localise, in percent.
    miss_percent: float
    num_models_used: int


# --------------------------------------------------------------------------
# Feedback
# --------------------------------------------------------------------------


class FeedbackCreate(BaseModel):
    prediction_id: int
    is_correct: bool
    correct_label: int | None = Field(default=None, ge=0)
    correct_label_text: str | None = Field(default=None, max_length=100)
    notes: str | None = None
    confidence: Confidence | None = None


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    prediction_id: int
    is_correct: bool | None
    correct_label: int | None = None
    correct_label_text: str | None = None
    notes: str | None = None
    confidence: str | None = None
    created_at: datetime


class ModelFeedbackCreate(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str = Field(max_length=64)
    predicted_label: int | None = Field(default=None, ge=0)
    predicted_label_text: str | None = Field(default=None, max_length=100)
    predicted_prob: float | None = None
    is_correct: bool | None = None
    correct_label: int | None = Field(default=None, ge=0)
    correct_label_text: str | None = Field(default=None, max_length=100)
    model_confidence: Confidence | None = None
    model_notes: str | None = None


class DetailedFeedbackRequest(BaseModel):
    """Rate the ensemble and each member in a single call."""

    prediction_id: int
    ensemble_feedback: FeedbackCreate
    model_feedbacks: list[ModelFeedbackCreate] = Field(default_factory=list)


class DetailedFeedbackResponse(BaseModel):
    ensemble_feedback_id: int
    model_feedbacks_count: int
    message: str = "Detailed feedback recorded"


# --------------------------------------------------------------------------
# Reads
# --------------------------------------------------------------------------


class PredictionDetail(BaseModel):
    id: int
    created_at: datetime | None
    ensemble_top1_label: int
    ensemble_top1_prob: float
    ensemble_top1_tr: str | None = None
    ensemble_top1_en: str | None = None
    ensemble_top5: list[dict[str, Any]]
    models: dict[str, ModelResult]
    num_frames: int
    miss_percent: float
    num_models_used: int
    has_feedback: bool = False
    feedback_is_correct: bool | None = None


class PredictionSummary(BaseModel):
    id: int
    created_at: datetime | None
    ensemble_top1_label: int
    ensemble_top1_prob: float
    ensemble_top1_tr: str | None = None
    num_models_used: int
    has_feedback: bool
    feedback_is_correct: bool | None = None


# --------------------------------------------------------------------------
# Stats and metadata
# --------------------------------------------------------------------------


class LabelInfo(BaseModel):
    label: int
    tr: str
    en: str


class LabelListResponse(BaseModel):
    count: int
    labels: list[LabelInfo]


class ModelInfo(BaseModel):
    name: str
    checkpoint: str
    num_classes: int
    input_dim: int
    target_len: int
    include_mask: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    device: str
    database: Literal["up", "down"]
    models_loaded: int
    model_names: list[str]
    models: list[ModelInfo]
    failed: list[dict[str, str]]
    input_dim: int
    num_classes: int
    target_len: int
    include_mask: bool


class StatsRow(BaseModel):
    """A single row of any of the aggregate statistics endpoints."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())


class StatsResponse(BaseModel):
    stats: list[dict[str, Any]]
