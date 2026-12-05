"""Server-side inference latency, for one model and for the ensemble.

Goes through app.ml.registry, the four deployed checkpoints and
torch.inference_mode, one sample at a time, since the API has no batching.

Covers the forward pass and the softmax averaging. Landmark extraction runs
in the browser and is timed by web/bench.html; HTTP and database work are
not included.

Usage:
    python ml/scripts/revision/latency.py                 # CPU, as deployed
    python ml/scripts/revision/latency.py --device cuda
    python ml/scripts/revision/latency.py --threads 1

Report the thread count with the number: --threads pins it, otherwise torch
picks it from the machine.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "serve"))

WARMUP = 20
REPEATS = 200


def cpu_name() -> str:
    """CPU model string, specific enough to cite."""
    if platform.system() == "Windows":
        return platform.processor() or "unknown CPU"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def quantile(sorted_values: list[float], q: float) -> float:
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    rest = pos - low
    if low + 1 >= len(sorted_values):
        return sorted_values[low]
    return sorted_values[low] + rest * (sorted_values[low + 1] - sorted_values[low])


def summarise(name: str, times_ms: list[float]) -> dict[str, object]:
    ordered = sorted(times_ms)
    return {
        "what": name,
        "n": len(times_ms),
        "mean_ms": statistics.fmean(times_ms),
        "sd_ms": statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "median_ms": quantile(ordered, 0.5),
        "p95_ms": quantile(ordered, 0.95),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def time_calls(fn, device: torch.device) -> list[float]:
    """Call fn REPEATS times after WARMUP calls; returns milliseconds."""
    times: list[float] = []
    for i in range(WARMUP + REPEATS):
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000.0
        if i >= WARMUP:
            times.append(elapsed)
    return times


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "ml" / "results" / "revision" / "latency.json",
    )
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    # Set before importing the registry: it reads MODEL_DIR at import time.
    import os

    os.environ.setdefault("MODEL_DIR", str(REPO / "serve" / "models"))
    if args.device == "cpu":
        os.environ["FORCE_CPU"] = "1"

    from app.ml.registry import ModelRegistry  # noqa: PLC0415

    registry = ModelRegistry.discover()
    if not registry.is_ready:
        raise SystemExit("no models loaded; check serve/models/")
    device = registry.device
    print(f"{len(registry.loaded)} models on {device.type}: {', '.join(registry.names)}\n")

    reference = registry.reference
    rng = np.random.default_rng(0)
    features = rng.normal(0.0, 0.25, size=(reference.target_len, reference.input_dim)).astype(
        np.float32
    )
    batch = torch.from_numpy(features).unsqueeze(0).to(device)

    results = []

    # Forward pass of one model.
    single = registry.loaded[0]

    def one_model() -> None:
        with torch.inference_mode():
            single.model(batch)

    results.append(
        summarise(f"single model ({single.name}), forward pass", time_calls(one_model, device))
    )

    # Each checkpoint separately, for the spread.
    for entry in registry.loaded:

        def forward(m=entry.model) -> None:
            with torch.inference_mode():
                m(batch)

        results.append(summarise(f"  {entry.name}", time_calls(forward, device)))

    # As the API runs it: four forwards, averaging, top-k.
    def ensemble() -> None:
        registry.predict(features, miss_ratio=0.0, top_k=5)

    results.append(
        summarise(
            f"{len(registry.loaded)}-model ensemble, as the API runs it",
            time_calls(ensemble, device),
        )
    )

    width = max(len(str(r["what"])) for r in results)
    print(f"{'':{width}}   mean      sd   median     p95")
    for r in results:
        print(
            f"{r['what']:{width}}  {r['mean_ms']:6.2f}  {r['sd_ms']:6.2f}  "
            f"{r['median_ms']:6.2f}  {r['p95_ms']:6.2f}   ms"
        )

    payload = {
        "device": device.type,
        "cpu": cpu_name(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "warmup": WARMUP,
        "repeats": REPEATS,
        "input_shape": list(batch.shape),
        "models": registry.names,
        "measurements": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n{cpu_name()}, {torch.get_num_threads()} torch threads, torch {torch.__version__}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
