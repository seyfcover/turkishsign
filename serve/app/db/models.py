"""ORM models for predictions and user feedback.

Table and column names are kept exactly as deployed at turkishsign.com so the
production database (and the feedback collected for the paper) stays readable
without a migration.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON

from app.db.session import Base

#: The deployed columns are ``timestamp without time zone`` holding UTC.
JSONType = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Prediction(Base):
    """One inference request, with the ensemble result."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, index=True)

    # --- ensemble result --------------------------------------------------
    ensemble_top1_label: Mapped[int] = mapped_column(Integer, nullable=False)
    ensemble_top1_prob: Mapped[float] = mapped_column(Float, nullable=False)
    #: ``[{"label": int, "prob": float}, ...]``
    ensemble_top5: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)

    # --- input metadata ---------------------------------------------------
    num_frames: Mapped[int] = mapped_column(Integer, nullable=False)
    #: Share of the 75 expected landmarks MediaPipe could not localise.
    #: Used in the paper as a proxy for frame quality.
    miss_percent: Mapped[float] = mapped_column(Float, nullable=False)
    num_models_used: Mapped[int] = mapped_column(Integer, nullable=False)

    #: Sign the user had selected in the UI before signing, when available.
    user_intended_label: Mapped[int | None] = mapped_column(Integer, index=True)

    # --- request provenance ----------------------------------------------
    session_id: Mapped[str | None] = mapped_column(String(64), index=True)
    client_ip: Mapped[str | None] = mapped_column(String(45))  # IPv6-sized
    user_agent: Mapped[str | None] = mapped_column(String(256))

    feedback: Mapped[Feedback | None] = relationship(
        back_populates="prediction", uselist=False, lazy="selectin"
    )
    model_predictions: Mapped[list[ModelPrediction]] = relationship(
        back_populates="prediction", lazy="selectin"
    )


class ModelPrediction(Base):
    """Per-model output behind one ensemble prediction."""

    __tablename__ = "model_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False, index=True
    )

    model_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    top1_label: Mapped[int] = mapped_column(Integer, nullable=False)
    top1_prob: Mapped[float] = mapped_column(Float, nullable=False)
    top5: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, nullable=False)

    has_error: Mapped[bool] = mapped_column(Boolean, default=False)
    error_message: Mapped[str | None] = mapped_column(Text)

    prediction: Mapped[Prediction] = relationship(back_populates="model_predictions")


class Feedback(Base):
    """User verdict on the ensemble prediction. At most one per prediction."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    #: ``True`` correct, ``False`` wrong, ``None`` not answered.
    is_correct: Mapped[bool | None] = mapped_column(Boolean)

    correct_label: Mapped[int | None] = mapped_column(Integer)
    correct_label_text: Mapped[str | None] = mapped_column(String(100))

    notes: Mapped[str | None] = mapped_column(Text)
    #: ``very_sure`` | ``sure`` | ``unsure``
    confidence: Mapped[str | None] = mapped_column(String(20))

    prediction: Mapped[Prediction] = relationship(back_populates="feedback")


class ModelFeedback(Base):
    """User verdict on one individual model's prediction."""

    __tablename__ = "model_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    prediction_id: Mapped[int] = mapped_column(
        ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)

    # What the model said, denormalised so stats queries need no join.
    predicted_label: Mapped[int | None] = mapped_column(Integer)
    predicted_label_text: Mapped[str | None] = mapped_column(String(100))
    predicted_prob: Mapped[float | None] = mapped_column(Float)

    is_correct: Mapped[bool | None] = mapped_column(Boolean)
    correct_label: Mapped[int | None] = mapped_column(Integer)
    correct_label_text: Mapped[str | None] = mapped_column(String(100))

    model_confidence: Mapped[str | None] = mapped_column(String(20))
    model_notes: Mapped[str | None] = mapped_column(Text)

    prediction: Mapped[Prediction] = relationship()

    __table_args__ = (
        UniqueConstraint("prediction_id", "model_name", name="unique_model_feedback"),
    )


class DailyStats(Base):
    """Pre-aggregated daily counters for cheap reporting."""

    __tablename__ = "daily_stats"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    date: Mapped[datetime] = mapped_column(DateTime, unique=True, index=True)

    total_predictions: Mapped[int] = mapped_column(Integer, default=0)
    total_feedback: Mapped[int] = mapped_column(Integer, default=0)
    correct_predictions: Mapped[int] = mapped_column(Integer, default=0)
    incorrect_predictions: Mapped[int] = mapped_column(Integer, default=0)

    #: ``{"model_name": {"total": int, "correct": int}}``
    model_stats: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
