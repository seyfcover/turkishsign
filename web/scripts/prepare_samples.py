#!/usr/bin/env python3
"""Build ``web/samples/`` from your own local copy of AUTSL.

The front-end can play one short reference clip per sign, so that someone who
does not know Turkish Sign Language can see what to do before signing. Those
clips are frames of AUTSL, real and identifiable signers, so they are **not**
redistributed with this repository, neither in git nor as a release asset.
Generate them locally instead, from the dataset you obtained yourself under
its own licence.

Usage::

    python web/scripts/prepare_samples.py
    python web/scripts/prepare_samples.py --source data/grouped_videos_train --max-mb 1.5

Without the clips the application works normally; the reference panel just
shows a short note instead of a video.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_DIR / "data" / "grouped_videos_train"
DEFAULT_OUT = REPO_DIR / "web" / "samples"
NUM_CLASSES = 226


def find_clip(class_dir: Path, max_bytes: int) -> Path | None:
    """Pick the smallest clip under the size cap, for a snappy page."""
    clips = sorted(class_dir.glob("*.mp4"))
    if not clips:
        return None
    within = [c for c in clips if c.stat().st_size <= max_bytes]
    return min(within or clips, key=lambda c: c.stat().st_size)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="directory with one sub-directory per class id (default: %(default)s)",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    parser.add_argument(
        "--max-mb",
        type=float,
        default=2.0,
        help="prefer clips at or below this size, in MB (default: %(default)s)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite existing clips")
    args = parser.parse_args()

    if not args.source.is_dir():
        print(
            f"source not found: {args.source}\n\n"
            "Expected one directory per class id, each holding AUTSL clips:\n"
            "    data/grouped_videos_train/0/*.mp4\n"
            "    data/grouped_videos_train/1/*.mp4\n"
            "    ...\n\n"
            "AUTSL is not redistributed here. Request it from\n"
            "https://cvml.ankara.edu.tr/datasets/ and see data/README.md.",
            file=sys.stderr,
        )
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    max_bytes = int(args.max_mb * 1024 * 1024)

    copied = skipped = missing = 0
    for class_id in range(NUM_CLASSES):
        destination = args.out / f"{class_id}_sample.mp4"
        if destination.exists() and not args.force:
            skipped += 1
            continue

        class_dir = args.source / str(class_id)
        if not class_dir.is_dir():
            missing += 1
            continue

        clip = find_clip(class_dir, max_bytes)
        if clip is None:
            missing += 1
            continue

        shutil.copy2(clip, destination)
        copied += 1

    total = len(list(args.out.glob("*.mp4")))
    print(f"copied {copied}, already present {skipped}, unavailable {missing}")
    print(f"{total}/{NUM_CLASSES} reference clips in {args.out}")

    if missing:
        print(
            f"\n{missing} classes had no clip in {args.source}. "
            "The UI falls back to a note for those signs.",
            file=sys.stderr,
        )

    print(
        "\nThese clips are AUTSL footage of identifiable signers. "
        "Keep them local: web/samples/ is gitignored on purpose."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
