#!/usr/bin/env python3
"""Run web/bench.html under Playwright and save the result.

The page times client-side landmark extraction but has to be opened by hand.
Driving it from here keeps the number reproducible and records the browser,
GPU and core count with it.

Clicks the synthetic-frame button rather than the camera one: a headless run
has no camera. Holistic finds nothing in a synthetic frame and exits early, so
the page refuses to print a quotable sentence for it, and the output file is
named synthetic so it is not mistaken for the figure the paper reports. That
figure comes from mediapipe_parity.py, which runs on AUTSL frames and writes
ml/results/revision/mediapipe_js_latency.json.

Usage:
    python ml/scripts/revision/bench_mediapipe_js.py             # windowed
    python ml/scripts/revision/bench_mediapipe_js.py --headless  # software WebGL

Needs network access; the page pulls the same MediaPipe build from the CDN as
the deployed front end.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import http.server
import json
import socket
import socketserver
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
WEB = REPO / "web"
OUT = REPO / "ml" / "results" / "revision" / "mediapipe_js_synthetic_bench.json"


@contextlib.contextmanager
def serve(directory: Path):
    """Serve directory on a free port. The CDN needs a real origin."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    class Quiet(socketserver.TCPServer):
        allow_reuse_address = True

    httpd = Quiet(("127.0.0.1", port), handler)
    httpd.RequestHandlerClass.log_message = lambda *a, **k: None  # type: ignore[assignment]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        httpd.shutdown()
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="no window; software WebGL")
    parser.add_argument("--timeout", type=int, default=600, help="seconds to wait for the run")
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    with serve(WEB) as base, sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=args.headless,
            args=["--use-gl=angle", "--enable-gpu", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page()
        page.goto(f"{base}/bench.html")
        page.click("#runSynthetic")
        page.wait_for_selector("#resultCard:not([hidden])", timeout=args.timeout * 1000)

        rows = page.eval_on_selector_all(
            "#results tr",
            "trs => trs.map(tr => [tr.querySelector('th').innerText,"
            " tr.querySelector('td').innerText])",
        )
        sentence = page.inner_text("#sentence")
        browser.close()

    measurement = dict(rows)
    width = max(len(k) for k in measurement)
    for key, value in measurement.items():
        print(f"  {key:{width}}  {value}")
    print(f"\n{sentence}\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {"headless": args.headless, "measurement": measurement, "sentence": sentence}, indent=2
        ),
        encoding="utf-8",
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
