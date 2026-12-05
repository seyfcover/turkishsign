"""Application settings, resolved from environment variables.

Every value has a working default so that `uvicorn app.main:app` runs without
any configuration at all. Production overrides live in `deploy/.env`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# serve/app/core/config.py -> serve/
SERVE_DIR = Path(__file__).resolve().parents[2]
# serve/ -> repository root
REPO_DIR = SERVE_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- service identity -------------------------------------------------
    app_name: str = "Turkish Sign Language Recognition API"
    version: str = "2.2.0"
    debug: bool = False

    # --- database ---------------------------------------------------------
    database_url: str = Field(
        default="postgresql+asyncpg://autsl_user:autsl_password@postgres:5432/autsl_db",
        validation_alias="DATABASE_URL",
    )
    db_echo: bool = False

    # --- inference --------------------------------------------------------
    #: Directory holding one sub-directory per model, each with a single
    #: ``*.pt`` checkpoint. Discovery is automatic, so adding a model is a
    #: matter of dropping a folder in here.
    model_dir: Path = Field(default=SERVE_DIR / "models", validation_alias="MODEL_DIR")
    #: Force CPU inference even when a CUDA device is visible.
    force_cpu: bool = Field(default=False, validation_alias="FORCE_CPU")
    #: Number of classes the ensemble votes over (AUTSL has 226 signs).
    num_classes: int = 226
    #: How many ranked predictions each response carries.
    top_k: int = 5

    # --- static content ---------------------------------------------------
    #: Front-end directory (index.html, assets/, samples/).
    web_dir: Path = Field(default=REPO_DIR / "web", validation_alias="WEB_DIR")
    #: CSV mapping ClassId -> Turkish / English sign name.
    labels_csv: Path = Field(
        default=SERVE_DIR / "app" / "data" / "labels.csv",
        validation_alias="LABELS_CSV",
    )

    # --- http -------------------------------------------------------------
    #: Comma-separated list of allowed CORS origins; ``*`` allows all.
    cors_origins: str = Field(default="*", validation_alias="CORS_ORIGINS")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Settings are read once per process."""
    return Settings()


settings = get_settings()
