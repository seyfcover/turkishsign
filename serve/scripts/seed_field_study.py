#!/usr/bin/env python3
"""Load ``data/field-study/`` back into a database.

The inverse of ``export_field_study.py``. Useful for two things: bringing a
fresh development stack up with real data, so the statistics page has
something to show, and reproducing the published analysis from the CSVs alone.

Usage::

    python serve/scripts/seed_field_study.py                 # dev stack
    python serve/scripts/seed_field_study.py --truncate      # replace, do not append
    DATABASE_URL=postgresql://user:pass@host:5432/autsl_db \
        python serve/scripts/seed_field_study.py

Refuses to run against a database that already holds rows unless you pass
``--truncate`` or ``--append``, so it cannot quietly duplicate a live dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

try:
    import psycopg2
    from psycopg2.extras import execute_batch
except ImportError:  # pragma: no cover
    sys.exit("psycopg2 is required: pip install -r serve/requirements.txt")

REPO_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_DIR / "data" / "field-study"
DEFAULT_DSN = "postgresql://autsl_user:autsl_password@localhost:5432/autsl_db"

#: Load order matters: predictions owns the rows the others reference.
TABLES: list[tuple[str, list[str], list[str]]] = [
    # (csv stem, columns, JSON columns)
    (
        "predictions",
        [
            "id",
            "created_at",
            "ensemble_top1_label",
            "ensemble_top1_prob",
            "ensemble_top5",
            "num_frames",
            "miss_percent",
            "num_models_used",
        ],
        ["ensemble_top5"],
    ),
    (
        "model_predictions",
        ["prediction_id", "model_name", "top1_label", "top1_prob", "top5", "has_error"],
        ["top5"],
    ),
    (
        "feedback",
        [
            "prediction_id",
            "created_at",
            "is_correct",
            "correct_label",
            "correct_label_text",
            "confidence",
        ],
        [],
    ),
    (
        "model_feedback",
        [
            "prediction_id",
            "model_name",
            "created_at",
            "predicted_label",
            "predicted_label_text",
            "predicted_prob",
            "is_correct",
            "correct_label",
            "correct_label_text",
        ],
        [],
    ),
]

BOOLEANS = {"t": True, "true": True, "f": False, "false": False}


def convert(value: str, column: str, json_columns: list[str]):
    if value == "":
        return None
    if column in json_columns:
        return json.dumps(json.loads(value))
    if value.lower() in BOOLEANS and column in {"has_error", "is_correct"}:
        return BOOLEANS[value.lower()]
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=os.getenv("DATABASE_URL", DEFAULT_DSN))
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--truncate", action="store_true", help="clear the tables first")
    parser.add_argument("--append", action="store_true", help="insert even if rows exist")
    args = parser.parse_args()

    dsn = args.dsn.replace("postgresql+asyncpg://", "postgresql://")

    missing = [name for name, _, _ in TABLES if not (args.source / f"{name}.csv").exists()]
    if missing:
        print(f"missing CSVs in {args.source}: {', '.join(missing)}", file=sys.stderr)
        return 1

    with psycopg2.connect(dsn) as conn, conn.cursor() as cursor:
        cursor.execute("SELECT count(*) FROM predictions")
        existing = cursor.fetchone()[0]

        if existing and not (args.truncate or args.append):
            print(
                f"predictions already holds {existing} rows.\n"
                "Pass --truncate to replace them, or --append to add anyway.",
                file=sys.stderr,
            )
            return 1

        if args.truncate:
            cursor.execute(
                "TRUNCATE model_feedback, feedback, model_predictions, predictions "
                "RESTART IDENTITY CASCADE"
            )
            print("truncated existing rows")

        for name, columns, json_columns in TABLES:
            with (args.source / f"{name}.csv").open(encoding="utf-8", newline="") as fh:
                rows = [
                    tuple(convert(row[c], c, json_columns) for c in columns)
                    for row in csv.DictReader(fh)
                ]

            if not rows:
                print(f"{name + '.csv':26s}      0 rows")
                continue

            placeholders = ", ".join(["%s"] * len(columns))
            execute_batch(
                cursor,
                f"INSERT INTO {name} ({', '.join(columns)}) VALUES ({placeholders}) "
                f"ON CONFLICT DO NOTHING",
                rows,
                page_size=500,
            )
            print(f"{name + '.csv':26s} {len(rows):6d} rows")

        # predictions carries explicit ids, so the sequence must be moved past them.
        cursor.execute(
            "SELECT setval(pg_get_serial_sequence('predictions', 'id'), "
            "COALESCE((SELECT max(id) FROM predictions), 1))"
        )

    print("\nseeded. The statistics page at /stats now has data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
