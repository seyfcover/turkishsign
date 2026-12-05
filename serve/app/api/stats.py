"""Aggregate statistics over collected feedback.

These are the queries behind the field-study figures in the paper. They read
the feedback tables directly in SQL, because the aggregations (per-session
majority votes, per-label accuracy over 226 classes) are far cheaper to express
there than in Python.

``serve/scripts/export_field_study.py`` writes the same numbers to
``data/field-study/`` as CSV.
"""

from __future__ import annotations

from fastapi import APIRouter
from sqlalchemy import text

from app.api.deps import DbSession
from app.schemas import StatsResponse

router = APIRouter(tags=["statistics"])

#: Trailing parenthetical disambiguators the UI appends to label text,
#: e.g. "bal (honey)" -> "bal".
_STRIP_SUFFIX = r"'\s*\([^)]*\)$'"


# Accuracy per sign, aggregated per prediction session first: a session counts
# as correct when at least half of the models that ran on it were correct.
SQL_LABEL_STATS = f"""
WITH session_labels AS (
    SELECT
        mf.prediction_id,
        CASE WHEN bool_or(mf.is_correct) THEN
                 min(CASE WHEN mf.is_correct THEN mf.predicted_label END)
             ELSE min(coalesce(mf.correct_label, mf.predicted_label))
        END AS label_id,
        CASE WHEN bool_or(mf.is_correct) THEN
                 min(CASE WHEN mf.is_correct
                     THEN regexp_replace(mf.predicted_label_text, {_STRIP_SUFFIX}, '') END)
             ELSE min(coalesce(
                     regexp_replace(mf.correct_label_text, {_STRIP_SUFFIX}, ''),
                     regexp_replace(mf.predicted_label_text, {_STRIP_SUFFIX}, '')))
        END AS label_text,
        (sum(CASE WHEN mf.is_correct THEN 1 ELSE 0 END) * 2 >= count(*)) AS is_correct,
        avg(mf.predicted_prob) AS avg_confidence
    FROM model_feedback mf
    WHERE mf.is_correct IS NOT NULL
    GROUP BY mf.prediction_id
)
SELECT label_id,
       label_text,
       count(*) AS total_predictions,
       sum(CASE WHEN is_correct THEN 1 ELSE 0 END) AS correct_count,
       avg(avg_confidence) AS avg_confidence,
       round(100.0 * sum(CASE WHEN is_correct THEN 1 ELSE 0 END) / count(*), 2) AS accuracy
FROM session_labels
WHERE label_id IS NOT NULL AND label_text IS NOT NULL
GROUP BY label_id, label_text
HAVING count(*) >= :min_samples
ORDER BY accuracy DESC, total_predictions DESC
LIMIT :limit
"""

# Which model performs best on which sign.
SQL_MODEL_LABEL_STATS = f"""
WITH resolved AS (
    SELECT
        mf.model_name,
        CASE WHEN mf.is_correct THEN mf.predicted_label
             ELSE coalesce(mf.correct_label, mf.predicted_label)
        END AS label_id,
        CASE WHEN mf.is_correct
             THEN regexp_replace(mf.predicted_label_text, {_STRIP_SUFFIX}, '')
             ELSE regexp_replace(
                      coalesce(mf.correct_label_text, mf.predicted_label_text),
                      {_STRIP_SUFFIX}, '')
        END AS label_text,
        mf.is_correct,
        mf.predicted_prob
    FROM model_feedback mf
)
SELECT model_name,
       label_id,
       label_text,
       count(*) AS total_predictions,
       sum(CASE WHEN is_correct THEN 1 ELSE 0 END) AS correct_count,
       sum(CASE WHEN is_correct = false THEN 1 ELSE 0 END) AS incorrect_count,
       avg(predicted_prob) AS avg_confidence,
       round(100.0 * sum(CASE WHEN is_correct THEN 1 ELSE 0 END) / count(*), 2) AS accuracy
FROM resolved
GROUP BY model_name, label_id, label_text
ORDER BY label_text, model_name
LIMIT :limit
"""

# Overall ensemble accuracy on the validated subset.
SQL_ENSEMBLE_STATS = """
SELECT count(*) AS total_feedbacks,
       sum(CASE WHEN f.is_correct THEN 1 ELSE 0 END) AS correct_count,
       avg(p.ensemble_top1_prob) AS avg_confidence,
       count(DISTINCT f.prediction_id) AS unique_predictions
FROM feedback f
JOIN predictions p ON p.id = f.prediction_id
WHERE f.is_correct IS NOT NULL
"""

# Overall accuracy per individual model.
SQL_MODEL_STATS = """
SELECT mf.model_name,
       count(*) AS total_feedbacks,
       sum(CASE WHEN mf.is_correct THEN 1 ELSE 0 END) AS correct_count,
       avg(mf.predicted_prob) AS avg_confidence,
       count(DISTINCT mf.prediction_id) AS unique_predictions
FROM model_feedback mf
WHERE mf.is_correct IS NOT NULL
GROUP BY mf.model_name
ORDER BY 100.0 * sum(CASE WHEN mf.is_correct THEN 1 ELSE 0 END) / count(*) DESC
"""


def _round(value: object, digits: int = 4) -> float:
    return round(float(value), digits) if value is not None else 0.0


@router.get("/stats/labels", response_model=StatsResponse, summary="Accuracy per sign")
async def label_stats(db: DbSession, min_samples: int = 2, limit: int = 300) -> StatsResponse:
    """Per-sign field accuracy, over signs with at least ``min_samples`` sessions."""
    rows = await db.execute(text(SQL_LABEL_STATS), {"min_samples": min_samples, "limit": limit})
    return StatsResponse(
        stats=[
            {
                "label_id": row.label_id,
                "label_text": row.label_text,
                "total_predictions": int(row.total_predictions),
                "correct_count": int(row.correct_count),
                "accuracy": float(row.accuracy),
                "avg_confidence": _round(row.avg_confidence),
            }
            for row in rows
        ]
    )


@router.get(
    "/stats/model-labels",
    response_model=StatsResponse,
    summary="Accuracy per model per sign",
)
async def model_label_stats(db: DbSession, limit: int = 5000) -> StatsResponse:
    rows = await db.execute(text(SQL_MODEL_LABEL_STATS), {"limit": limit})
    return StatsResponse(
        stats=[
            {
                "model_name": row.model_name,
                "label_id": row.label_id,
                "label_text": row.label_text,
                "total_predictions": int(row.total_predictions),
                "correct_count": int(row.correct_count),
                "incorrect_count": int(row.incorrect_count),
                "accuracy": float(row.accuracy),
                "avg_confidence": _round(row.avg_confidence),
            }
            for row in rows
        ]
    )


@router.get("/stats/ensemble", response_model=StatsResponse, summary="Overall ensemble accuracy")
async def ensemble_stats(db: DbSession) -> StatsResponse:
    row = (await db.execute(text(SQL_ENSEMBLE_STATS))).one_or_none()
    if row is None or not row.total_feedbacks:
        return StatsResponse(
            stats=[
                {
                    "total_feedbacks": 0,
                    "correct_count": 0,
                    "accuracy": 0.0,
                    "avg_confidence": 0.0,
                    "unique_predictions": 0,
                }
            ]
        )
    return StatsResponse(
        stats=[
            {
                "total_feedbacks": int(row.total_feedbacks),
                "correct_count": int(row.correct_count),
                "accuracy": round(100.0 * row.correct_count / row.total_feedbacks, 2),
                "avg_confidence": _round(row.avg_confidence),
                "unique_predictions": int(row.unique_predictions),
            }
        ]
    )


@router.get("/stats/models", response_model=StatsResponse, summary="Overall accuracy per model")
async def model_stats(db: DbSession) -> StatsResponse:
    rows = await db.execute(text(SQL_MODEL_STATS))
    return StatsResponse(
        stats=[
            {
                "model_name": row.model_name,
                "total_feedbacks": int(row.total_feedbacks),
                "correct_count": int(row.correct_count),
                "accuracy": round(100.0 * row.correct_count / row.total_feedbacks, 2)
                if row.total_feedbacks
                else 0.0,
                "avg_confidence": _round(row.avg_confidence),
                "unique_predictions": int(row.unique_predictions),
            }
            for row in rows
        ]
    )
