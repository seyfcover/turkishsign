#!/usr/bin/env python3
"""Landmark agreement between the Python and JavaScript Holistic extractors,
plus the per-frame cost of the JavaScript one on real frames.

Training built its cache with the Python implementation; the deployed front
end uses MediaPipe.js. Both are run over the same pixels here: frames are
decoded once with OpenCV and written out as PNG, Python reads those PNGs and
the browser loads the same files over HTTP, so no video decoder differs
between the two. Options match ml/scripts/build_holistic_cache.py
(model_complexity 1, streaming mode, detection and tracking confidence 0.5,
smoothing on).

Reports:
  * mean and median absolute difference in normalised x and y, over landmarks
    both sides detected in the same frame;
  * how often they disagree about whether a landmark was visible at all, which
    is what the detection mask encodes;
  * per-frame cost of the browser extractor.

Needs two interpreters. The repository .venv has mediapipe 0.10.14 and its
legacy solutions.holistic API, which is what built the training cache;
mediapipe 1.x ships the Tasks API only. Playwright sits in the outer
interpreter. Hence three stages over a shared working directory:

    .venv/Scripts/python ml/scripts/revision/mediapipe_parity.py --stage python  --workdir build/parity --videos 5
    python ml/scripts/revision/mediapipe_parity.py --stage browser --workdir build/parity
    python ml/scripts/revision/mediapipe_parity.py --stage compare --workdir build/parity
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import http.server
import json
import socket
import socketserver
import statistics
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
AUTSL_TEST = REPO / "data" / "AUTSL" / "test"
OUT = REPO / "ml" / "results" / "revision" / "mediapipe_parity.json"

N_POINTS = 75  # 33 pose + 21 left hand + 21 right hand, as the pipeline uses
WARMUP = 5  # frames discarded from the timings; see stage_compare

HARNESS = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>parity harness</title>
<script src="https://cdn.jsdelivr.net/npm/@mediapipe/holistic/holistic.js"></script>
</head><body>
<p id="status">loading</p>
<script>
'use strict';
// Same build and same options as web/js/mediaPipe.js and as the Python
// extractor in ml/scripts/build_holistic_cache.py.
const holistic = new Holistic({
  locateFile: (f) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic/${f}`,
});
holistic.setOptions({
  modelComplexity: 1,
  smoothLandmarks: true,
  minDetectionConfidence: 0.5,
  minTrackingConfidence: 0.5,
});

function pack(results) {
  // 75 x 3, NaN where the landmark was not produced: the Python layout.
  const pts = new Array(75).fill(null);
  const put = (list, offset, count) => {
    if (!list) return;
    for (let i = 0; i < Math.min(count, list.length); i++) {
      pts[offset + i] = [list[i].x, list[i].y, list[i].z];
    }
  };
  put(results.poseLandmarks, 0, 33);
  put(results.leftHandLandmarks, 33, 21);
  put(results.rightHandLandmarks, 54, 21);
  return pts;
}

function load(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

window.runParity = async (groups) => {
  const out = [];
  let pending = null;
  holistic.onResults((r) => { if (pending) pending(r); });

  for (const group of groups) {
    // A new clip is a new tracking context for the Python side too, because
    // each video is opened separately there.
    for (const src of group.frames) {
      const img = await load(src);
      const started = performance.now();
      const results = await new Promise((resolve) => {
        pending = resolve;
        holistic.send({ image: img });
      });
      const ms = performance.now() - started;
      out.push({ video: group.video, points: pack(results), ms: ms });
    }
  }
  document.getElementById('status').textContent = 'done';
  return out;
};
</script></body></html>
"""


@contextlib.contextmanager
def serve(directory: Path):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    class Quiet(socketserver.TCPServer):
        allow_reuse_address = True

    httpd = Quiet(("127.0.0.1", port), handler)
    httpd.RequestHandlerClass.log_message = lambda *a, **k: None  # type: ignore[assignment]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def dump_frames(video: Path, into: Path) -> list[Path]:
    into.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    paths = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        path = into / f"{index:04d}.png"
        cv2.imwrite(str(path), frame)
        paths.append(path)
        index += 1
    cap.release()
    return paths


def python_landmarks(frames: list[Path]) -> tuple[np.ndarray, list[float]]:
    # Legacy solutions API, as in build_holistic_cache.py.
    from mediapipe.python.solutions import holistic as mp_holistic  # noqa: PLC0415

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    out = np.full((len(frames), N_POINTS, 3), np.nan, dtype=np.float64)
    times: list[float] = []
    try:
        for f, path in enumerate(frames):
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            started = time.perf_counter()
            res = holistic.process(rgb)
            times.append((time.perf_counter() - started) * 1000.0)
            for marks, offset, count in (
                (res.pose_landmarks, 0, 33),
                (res.left_hand_landmarks, 33, 21),
                (res.right_hand_landmarks, 54, 21),
            ):
                if marks is None:
                    continue
                for i, lm in enumerate(marks.landmark[:count]):
                    out[f, offset + i] = (lm.x, lm.y, lm.z)
    finally:
        holistic.close()
    return out, times


def stage_python(workdir: Path, n_videos: int) -> None:
    """Decode the frames once and run the legacy Python extractor over them."""
    videos = sorted(AUTSL_TEST.glob("*_color.mp4"))
    if not videos:
        raise SystemExit(f"no videos under {AUTSL_TEST}")
    # Stride through the directory; the first few files are all one signer.
    step = max(1, len(videos) // n_videos)
    chosen = videos[::step][:n_videos]

    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "harness.html").write_text(HARNESS, encoding="utf-8")

    groups, points, times = [], [], []
    for video in chosen:
        frames = dump_frames(video, workdir / video.stem)
        print(f"{video.name}: {len(frames)} frames")
        pts, ms = python_landmarks(frames)
        points.append(pts)
        times.extend(ms)
        groups.append({"video": video.stem, "frames": [f"/{video.stem}/{f.name}" for f in frames]})

    np.save(workdir / "python_points.npy", np.concatenate(points, axis=0))
    (workdir / "plan.json").write_text(
        json.dumps(
            {"videos": [v.name for v in chosen], "groups": groups, "python_ms": times}, indent=2
        ),
        encoding="utf-8",
    )
    print(f"stage python done -> {workdir}")


def stage_browser(workdir: Path, headless: bool) -> None:
    """Run the same frames through MediaPipe.js in a real browser."""
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    plan = json.loads((workdir / "plan.json").read_text(encoding="utf-8"))
    with serve(workdir) as base, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=headless,
            args=["--use-gl=angle", "--enable-gpu", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page()
        page.goto(f"{base}/harness.html")
        page.wait_for_function("typeof window.runParity === 'function'")
        groups = [
            {"video": g["video"], "frames": [base + f for f in g["frames"]]} for g in plan["groups"]
        ]
        records = page.evaluate("g => window.runParity(g)", groups)
        renderer = page.evaluate(
            "() => { const gl = document.createElement('canvas').getContext('webgl');"
            " const e = gl.getExtension('WEBGL_debug_renderer_info');"
            " return e ? gl.getParameter(e.UNMASKED_RENDERER_WEBGL) : 'unknown'; }"
        )
        agent = page.evaluate("() => navigator.userAgent")
        browser.close()

    js = np.full((len(records), N_POINTS, 3), np.nan)
    times = []
    for i, rec in enumerate(records):
        times.append(rec["ms"])
        for j, value in enumerate(rec["points"]):
            if value is not None:
                js[i, j] = value
    np.save(workdir / "js_points.npy", js)
    (workdir / "js_meta.json").write_text(
        json.dumps({"js_ms": times, "renderer": renderer, "user_agent": agent}, indent=2),
        encoding="utf-8",
    )
    print(f"stage browser done: {len(records)} frames on {renderer}")


def stage_compare(workdir: Path) -> None:
    plan = json.loads((workdir / "plan.json").read_text(encoding="utf-8"))
    meta = json.loads((workdir / "js_meta.json").read_text(encoding="utf-8"))
    py = np.load(workdir / "python_points.npy")
    js = np.load(workdir / "js_points.npy")
    if py.shape != js.shape:
        raise SystemExit(f"shape mismatch: python {py.shape}, js {js.shape}")

    seen_py = ~np.isnan(py[..., 0])
    seen_js = ~np.isnan(js[..., 0])
    both = seen_py & seen_js
    only_py = int((seen_py & ~seen_js).sum())
    only_js = int((~seen_py & seen_js).sum())
    total = int(py.shape[0] * N_POINTS)

    dx = np.abs(py[..., 0] - js[..., 0])[both]
    dy = np.abs(py[..., 1] - js[..., 1])[both]
    euclid = np.sqrt(dx**2 + dy**2)

    summary = {
        "videos": plan["videos"],
        "frames": int(py.shape[0]),
        "landmark_slots": total,
        "detected_by_both": int(both.sum()),
        "detected_by_python_only": only_py,
        "detected_by_js_only": only_js,
        "mask_agreement_percent": round(100 * (total - only_py - only_js) / total, 2),
        "abs_diff_x_mean": float(dx.mean()),
        "abs_diff_y_mean": float(dy.mean()),
        "abs_diff_xy_mean": float(euclid.mean()),
        "abs_diff_xy_median": float(np.median(euclid)),
        "abs_diff_xy_p95": float(np.percentile(euclid, 95)),
        # First frames pay for the WASM download and graph construction, once
        # per page load. Kept out of the mean and reported on their own.
        "warmup_frames_excluded": WARMUP,
        "js_first_frame_ms": float(meta["js_ms"][0]),
        "python_ms_mean": statistics.fmean(plan["python_ms"][WARMUP:]),
        "python_ms_median": statistics.median(plan["python_ms"][WARMUP:]),
        "js_ms_mean": statistics.fmean(meta["js_ms"][WARMUP:]),
        "js_ms_median": statistics.median(meta["js_ms"][WARMUP:]),
        "js_ms_p95": float(np.percentile(meta["js_ms"][WARMUP:], 95)),
        "renderer": meta["renderer"],
        "user_agent": meta["user_agent"],
    }

    print(f"{summary['frames']} frames from {len(plan['videos'])} videos, {total} landmark slots")
    print(
        f"  detected by both        {summary['detected_by_both']} "
        f"({100 * summary['detected_by_both'] / total:.1f}%)"
    )
    print(
        f"  python only / js only   {only_py} / {only_js}  "
        f"(agreement {summary['mask_agreement_percent']}%)"
    )
    print(
        f"  mean |dx|, |dy|         {summary['abs_diff_x_mean']:.5f}, "
        f"{summary['abs_diff_y_mean']:.5f} (normalised)"
    )
    print(
        f"  |d| mean/median/p95     {summary['abs_diff_xy_mean']:.5f} / "
        f"{summary['abs_diff_xy_median']:.5f} / {summary['abs_diff_xy_p95']:.5f}"
    )
    print(
        f"  per frame, after {WARMUP} warm-up   python {summary['python_ms_mean']:.1f} ms | "
        f"js {summary['js_ms_mean']:.1f} ms "
        f"(median {summary['js_ms_median']:.1f}, p95 {summary['js_ms_p95']:.1f})"
    )
    print(
        f"  first frame of a session     {summary['js_first_frame_ms'] / 1000:.1f} s "
        "(WASM download and graph construction, paid once)"
    )
    print(f"  renderer  {summary['renderer']}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("python", "browser", "compare"))
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--videos", type=int, default=5)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    if args.stage == "python":
        stage_python(args.workdir, args.videos)
    elif args.stage == "browser":
        stage_browser(args.workdir, args.headless)
    else:
        stage_compare(args.workdir)


if __name__ == "__main__":
    main()
