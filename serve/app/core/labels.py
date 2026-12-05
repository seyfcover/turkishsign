"""The 226 AUTSL sign labels, with Turkish and English names.

The model only ever emits a class index. Everything user-facing goes through
this table so that the index -> name mapping exists in exactly one place.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.core.config import settings


@dataclass(frozen=True, slots=True)
class SignLabel:
    class_id: int
    tr: str
    en: str


@lru_cache
def _load(path: Path) -> dict[int, SignLabel]:
    labels: dict[int, SignLabel] = {}
    if not path.exists():  # the service must still start without the CSV
        return labels
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                class_id = int(row["ClassId"])
            except (KeyError, TypeError, ValueError):
                continue
            labels[class_id] = SignLabel(
                class_id=class_id,
                tr=(row.get("TR") or "").strip(),
                en=(row.get("EN") or "").strip(),
            )
    return labels


def all_labels() -> dict[int, SignLabel]:
    return _load(settings.labels_csv)


def label_tr(class_id: int) -> str | None:
    label = all_labels().get(class_id)
    return label.tr if label else None


def label_en(class_id: int) -> str | None:
    label = all_labels().get(class_id)
    return label.en if label else None


def decorate(class_id: int, prob: float) -> dict[str, object]:
    """Build the prediction dict used throughout the API responses."""
    label = all_labels().get(class_id)
    return {
        "label": class_id,
        "prob": prob,
        "label_tr": label.tr if label else None,
        "label_en": label.en if label else None,
    }
