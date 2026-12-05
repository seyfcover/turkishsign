#!/usr/bin/env python3
"""Export the field-study database to the CSV files under ``data/field-study/``.

All rows are exported: 2,017 predictions and 1,235 user-validated feedback
records at turkishsign.com, the last of them from 1 July 2026. The nine-day
study window is 17 March to 2 May 2026 and holds 1,979 of the predictions and
1,233 of the verdicts; the rest is the authors' own later testing, marked by
the in_study_window column. Filter on it to reproduce the published analysis.

The six summary tables the figures are drawn from are not written here.
ml/scripts/revision/field_analysis.py derives them from these CSVs, needs no
database, and scores the ensemble on its own top-1 prediction instead of the
majority-vote flag the application stored. One source for them keeps the two
from drifting apart.

Usage::

    # against the development compose stack
    python serve/scripts/export_field_study.py

    # against any other instance
    DATABASE_URL=postgresql://user:pass@host:5432/autsl_db \
        python serve/scripts/export_field_study.py --out data/field-study

Request provenance columns (``client_ip``, ``session_id``, ``user_agent``) are
never exported.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

try:
    import psycopg2
except ImportError:  # pragma: no cover
    sys.exit("psycopg2 is required: pip install -r serve/requirements.txt")

REPO_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_DIR / "data" / "field-study"
LABELS_CSV = REPO_DIR / "serve" / "app" / "data" / "labels.csv"

DEFAULT_DSN = "postgresql://autsl_user:autsl_password@localhost:5432/autsl_db"

# --------------------------------------------------------------------------
# The study window
# --------------------------------------------------------------------------
#
# The nine participants used the deployment between these dates. The service
# stayed reachable afterwards and recorded a small amount of the authors' own
# testing traffic, which is kept in the raw exports but flagged, and excluded
# from every summary table. Reported study statistics must use the window, or
# the "nine participants" description would not match the data.
STUDY_START = "2026-03-17"
STUDY_END = "2026-05-02"

#: Predicate over ``predictions.created_at``, reused by every query.
IN_WINDOW = f"(p.created_at::date BETWEEN DATE '{STUDY_START}' AND DATE '{STUDY_END}')"


# --------------------------------------------------------------------------
# Raw tables -- every row, with the window flagged
# --------------------------------------------------------------------------

RAW_QUERIES: dict[str, str] = {
    "predictions": f"""
        WITH clients AS (
            -- Pseudonymous client number, ordered by first appearance. Derived
            -- from the user-agent string, which is never exported: a hash of it
            -- would be trivially reversible, since user-agent strings carry
            -- little entropy. The number groups requests by device without
            -- identifying anyone, and cannot distinguish participants who
            -- shared a browser.
            SELECT user_agent, dense_rank() OVER (ORDER BY min(id)) AS client_id
            FROM predictions
            GROUP BY user_agent
        )
        SELECT p.id, p.created_at, p.ensemble_top1_label, p.ensemble_top1_prob,
               p.ensemble_top5::text AS ensemble_top5,
               p.num_frames, p.miss_percent, p.num_models_used,
               c.client_id,
               {IN_WINDOW} AS in_study_window
        FROM predictions p
        LEFT JOIN clients c ON c.user_agent IS NOT DISTINCT FROM p.user_agent
        ORDER BY p.id
    """,
    "model_predictions": f"""
        SELECT mp.prediction_id, mp.model_name, mp.top1_label, mp.top1_prob,
               mp.top5::text AS top5, mp.has_error,
               {IN_WINDOW} AS in_study_window
        FROM model_predictions mp
        JOIN predictions p ON p.id = mp.prediction_id
        ORDER BY mp.prediction_id, mp.model_name
    """,
    "feedback": f"""
        SELECT f.prediction_id, f.created_at, f.is_correct,
               f.correct_label, f.correct_label_text, f.confidence,
               {IN_WINDOW} AS in_study_window
        FROM feedback f
        JOIN predictions p ON p.id = f.prediction_id
        ORDER BY f.prediction_id
    """,
    "model_feedback": f"""
        SELECT mf.prediction_id, mf.model_name, mf.created_at,
               mf.predicted_label, mf.predicted_label_text, mf.predicted_prob,
               mf.is_correct, mf.correct_label, mf.correct_label_text,
               {IN_WINDOW} AS in_study_window
        FROM model_feedback mf
        JOIN predictions p ON p.id = mf.prediction_id
        ORDER BY mf.prediction_id, mf.model_name
    """,
}


def load_labels() -> dict[int, tuple[str, str]]:
    """``{class_id: (turkish, english)}`` from the canonical label table."""
    labels: dict[int, tuple[str, str]] = {}
    if not LABELS_CSV.exists():
        print(f"warning: {LABELS_CSV} missing, sign names will be blank")
        return labels
    with LABELS_CSV.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            labels[int(row["ClassId"])] = (row["TR"].strip(), row["EN"].strip())
    return labels


def write_csv(
    cursor,
    sql: str,
    path: Path,
    label_columns: dict[str, str],
    labels: dict[int, tuple[str, str]],
) -> int:
    cursor.execute(sql)
    columns = [d[0] for d in cursor.description]
    rows = cursor.fetchall()

    header = list(columns)
    for column, prefix in label_columns.items():
        index = header.index(column)
        header[index + 1 : index + 1] = [f"{prefix}_tr", f"{prefix}_en"]

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            record = dict(zip(columns, row, strict=True))
            out: list[object] = []
            for column in columns:
                out.append(record[column])
                if column in label_columns:
                    tr, en = labels.get(record[column], ("", ""))
                    out.extend([tr, en])
            writer.writerow(out)
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dsn",
        default=os.getenv("DATABASE_URL", DEFAULT_DSN),
        help="PostgreSQL DSN (default: $DATABASE_URL, else the dev stack)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args()

    # The service stores an asyncpg URL; psycopg2 wants the plain scheme.
    dsn = args.dsn.replace("postgresql+asyncpg://", "postgresql://")

    labels = load_labels()
    with psycopg2.connect(dsn) as conn, conn.cursor() as cursor:
        for name, sql in RAW_QUERIES.items():
            n = write_csv(cursor, sql, args.out / f"{name}.csv", {}, labels)
            print(f"{name + '.csv':40s} {n:6d} rows")

    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
