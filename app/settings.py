# app/settings.py
import logging
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict   # <-- the new import


log = logging.getLogger(__name__)

# ----------------------------------------------------------------------
# 1️⃣  Model‑wide configuration
# ----------------------------------------------------------------------
# - `extra="ignore"` lets you keep stray env‑vars without blowing up.
# - `env_file=".env"` makes the library automatically load the file at the
#   project root (you already have one).
# - `case_sensitive=False` means `ENABLE_DETECTRON2` and `enable_detectron2`
#   are treated the same.
# ----------------------------------------------------------------------
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore",          # <-- change from the default “forbid”
    )

    # --------------------- General ---------------------
    APP_NAME: str = Field(default="TeluguFormOCR‑MAX", env="APP_NAME")
    DEBUG: bool = Field(default=False, env="DEBUG")

    # --------------------- PDF conversion ---------------------
    PDF_DPI: int = Field(default=300, env="PDF_DPI")
    MAX_PAGES: int = Field(default=100, env="MAX_PAGES")

    # --------------------- Device / GPU ---------------------
    USE_GPU: bool = Field(default=False, env="USE_GPU")

    # --------------------- Detectron2 flag ---------------------
    # This flag decides whether we try to load the heavy Detectron2 fallback.
    # It can be set in .env as ENABLE_DETECTRON2=True / False
    ENABLE_DETECTRON2: bool = Field(default=False, env="ENABLE_DETECTRON2")

    # --------------------- Model / checkpoint paths ---------------------
    YOLO_MODEL_PATH: str = Field(default="", env="YOLO_MODEL_PATH")
    REGION_CLASSIFIER_CHECKPOINT: str = Field(
        default="", env="REGION_CLASSIFIER_CHECKPOINT"
    )
    CNN_PREPROCESS_CHECKPOINT: str = Field(
        default="", env="CNN_PREPROCESS_CHECKPOINT"
    )
    TROCR_CHECKPOINT: str = Field(default="", env="TROCR_CHECKPOINT")

    # --------------------- Search backend ---------------------
    SEARCH_BACKEND: str = Field(default="sqlite", env="SEARCH_BACKEND")  # “sqlite” or “elastic”
    SQLITE_DB_PATH: str = Field(default="search_index.db", env="SQLITE_DB_PATH")
    ELASTIC_URL: str = Field(default="", env="ELASTIC_URL")  # only used if SEARCH_BACKEND=elastic

# Export a ready‑made instance that the rest of the code can import
settings = Settings()
