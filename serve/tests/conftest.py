"""Test fixtures: an app wired to an in-memory SQLite database.

The real service runs on PostgreSQL, but nothing on the request path is
Postgres-specific except the aggregate statistics SQL, which is covered
separately. Running the API tests on SQLite keeps them hermetic.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio

SERVE_DIR = Path(__file__).resolve().parents[1]
if str(SERVE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVE_DIR))

NUM_LANDMARKS = 75
NUM_COORDS = 3


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def landmark_sequence():
    """Factory for a synthetic ``(frames, 75, 3)`` payload with missing points."""

    def build(frames: int = 50, miss_rate: float = 0.05, seed: int = 0) -> list:
        rng = np.random.default_rng(seed)
        seq = rng.normal(0.5, 0.15, size=(frames, NUM_LANDMARKS, NUM_COORDS))
        if miss_rate:
            seq[rng.random((frames, NUM_LANDMARKS)) < miss_rate] = np.nan
        return [
            [[None if np.isnan(c) else float(c) for c in point] for point in frame] for frame in seq
        ]

    return build


@pytest_asyncio.fixture
async def client(tmp_path, monkeypatch):
    """An httpx client against the app, backed by a throwaway SQLite file.

    Models are not loaded: the prediction endpoint is exercised with a stub
    registry in ``test_api.py``, which keeps the suite fast and GPU-free.
    """
    import httpx
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.db import session as session_module
    from app.db.session import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    sessions = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)

    monkeypatch.setattr(session_module, "engine", engine)
    monkeypatch.setattr(session_module, "SessionLocal", sessions)

    import app.db.models  # noqa: F401  (register the mappers)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    from app.main import create_app

    app = create_app()

    # Skip model discovery and schema creation; both are covered elsewhere.
    app.router.lifespan_context = _noop_lifespan

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
        http.app = app
        yield http

    await engine.dispose()


def _noop_lifespan(app):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _ctx(_app):
        yield

    return _ctx(app)
