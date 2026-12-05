"""FastAPI application for the Turkish Sign Language recogniser.

Serves the four-model ensemble described in the paper, the browser front-end
that feeds it MediaPipe landmarks, and the feedback endpoints that collected
the field-study dataset.

Every endpoint is reachable twice:

* under ``/api/...`` -- the canonical prefix the front-end and the nginx
  reverse proxy use;
* at the bare path (``/predict``, ``/health``, ...) -- kept so the service can
  be called directly, without a proxy, and so older clients keep working.

Run locally with::

    uvicorn app.main:app --reload --port 8080
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.routing import Route

from app.api.router import api_router
from app.core.config import settings
from app.db.session import close_db, init_db
from app.ml.registry import ModelRegistry

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DESCRIPTION = """
Skeleton-based isolated sign recognition for Turkish Sign Language, over the
226-sign AUTSL vocabulary.

A client extracts 75 MediaPipe Holistic landmarks per frame and posts the
sequence to `/api/predict`. The service normalises and resamples it to a
50-frame tensor, runs four CNN-FPM-BiLSTM-Attention models, and returns the
softmax-averaged ranking together with each model's own prediction.

Ratings posted back to `/api/feedback` are what the published field study is
built on.
"""


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load models and prepare the schema before the first request."""
    app.state.registry = ModelRegistry.discover()
    if not app.state.registry.is_ready:
        logger.warning(
            "no models loaded from %s - /predict will answer 503",
            settings.model_dir,
        )
    try:
        await init_db()
    except Exception:
        # A missing database must not stop the process: /health reports it and
        # the container orchestrator can retry.
        logger.exception("database initialisation failed")
    yield
    await close_db()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        description=DESCRIPTION,
        version=settings.version,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # Canonical, documented surface.
    app.include_router(api_router, prefix="/api")
    # Same handlers at the bare path, hidden from the schema to keep the
    # OpenAPI document free of duplicates.
    app.include_router(api_router, include_in_schema=False)

    _mount_frontend(app)
    return app


def _mount_frontend(app: FastAPI) -> None:
    """Serve ``web/`` directly, so the service runs without nginx.

    In production nginx serves these files and only proxies ``/api/``; the
    mounts below are the development and single-container path.
    """
    web_dir = settings.web_dir

    for name in ("assets", "css", "js", "samples"):
        directory = web_dir / name
        if directory.is_dir():
            app.mount(f"/{name}", StaticFiles(directory=directory), name=name)
        elif name == "samples":
            # Reference clips are AUTSL footage, generated locally rather than
            # shipped. Their absence is normal; the UI explains it.
            logger.info("no reference clips in %s (see web/scripts/prepare_samples.py)", directory)
        else:
            logger.warning("front-end directory missing: %s", directory)

    def page(filename: str):
        """Serve one HTML page, or explain where the API is if it is missing."""
        path = web_dir / filename

        async def handler(_request) -> FileResponse | JSONResponse:
            if path.is_file():
                return FileResponse(path)
            return JSONResponse(
                status_code=404,
                content={
                    "detail": (
                        f"front-end not found at {path}; the API is available "
                        "under /api (docs at /api/docs)"
                    )
                },
            )

        return handler

    # The recogniser, and the feedback dashboard built on /api/stats/*.
    app.router.routes.append(Route("/", page("index.html"), methods=["GET"]))
    app.router.routes.append(Route("/stats", page("stats.html"), methods=["GET"]))
    app.router.routes.append(Route("/stats.html", page("stats.html"), methods=["GET"]))
    # Measures MediaPipe.js extraction time in the visitor's own browser.
    app.router.routes.append(Route("/bench", page("bench.html"), methods=["GET"]))
    app.router.routes.append(Route("/bench.html", page("bench.html"), methods=["GET"]))


app = create_app()
