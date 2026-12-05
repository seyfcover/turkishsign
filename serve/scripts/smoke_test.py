#!/usr/bin/env python3
"""Post one synthetic landmark sequence to a running instance.

The prediction is meaningless -- the landmarks are random -- but it proves the
whole path works: request validation, pre-processing, all four models, the
database write, and the response shape.

Usage::

    python serve/scripts/smoke_test.py
    python serve/scripts/smoke_test.py --url https://your-deployment.example --frames 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np

NUM_LANDMARKS = 75
NUM_COORDS = 3


def build_payload(frames: int, miss_rate: float, seed: int) -> list:
    rng = np.random.default_rng(seed)
    seq = rng.normal(0.5, 0.15, size=(frames, NUM_LANDMARKS, NUM_COORDS))
    seq[rng.random((frames, NUM_LANDMARKS)) < miss_rate] = np.nan
    return [
        [[None if np.isnan(c) else round(float(c), 6) for c in point] for point in frame]
        for frame in seq
    ]


def post(url: str, body: dict, timeout: float) -> tuple[int, dict | str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080", help="service base URL")
    parser.add_argument("--frames", type=int, default=55, help="frames to synthesise")
    parser.add_argument("--miss-rate", type=float, default=0.05, help="share of missing landmarks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    base = args.url.rstrip("/")

    try:
        with urllib.request.urlopen(f"{base}/api/health", timeout=10) as response:
            health = json.loads(response.read())
    except Exception as exc:
        print(f"FAIL  cannot reach {base}/api/health: {exc}")
        return 1

    print(
        f"health   : {health['status']} ({health['models_loaded']} models, "
        f"{health['device']}, database {health['database']})"
    )

    started = time.perf_counter()
    status, body = post(
        f"{base}/api/predict",
        {"landmarks": build_payload(args.frames, args.miss_rate, args.seed)},
        args.timeout,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000

    if status != 200 or not isinstance(body, dict):
        print(f"FAIL  POST /api/predict -> {status}: {str(body)[:300]}")
        return 1

    top1 = body["top1"]
    print(f"predict  : {status} in {elapsed_ms:.0f} ms")
    print(
        f"top-1    : {top1['label']} {top1.get('label_tr')} "
        f"({top1.get('label_en')}) p={top1['prob']:.4f}"
    )
    print(f"top-5    : {[entry['label_tr'] or entry['label'] for entry in body['top5']]}")
    print(
        f"models   : {body['num_models_used']} used, {body['miss_percent']:.2f}% landmarks missing"
    )
    print(f"id       : {body['prediction_id']} (POST /api/feedback to rate it)")
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
