"""Konfigurasi terpusat berbasis environment variables (.env) untuk MotoRec."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - fallback bila python-dotenv belum terpasang
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent


def load_environment() -> None:
    """Memuat file .env di root proyek tanpa menimpa environment variables OS."""
    if load_dotenv is None:
        return
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)


def _resolve_path(raw: str | None, default: Path) -> Path:
    if not raw:
        return default
    p = Path(raw)
    return p if p.is_absolute() else (BASE_DIR / p).resolve()


@dataclass(frozen=True)
class Settings:
    app_env: str
    host: str
    port: int
    cors_origins: tuple[str, ...]
    bert_model_name: str
    force_fallback: bool
    local_bf16_dir: Path
    data_dir: Path
    static_dir: Path
    cache_dir: Path
    db_path: Path
    openblas_num_threads: str
    omp_num_threads: str
    mkl_num_threads: str
    numexpr_num_threads: str
    tokenizers_parallelism: str


def get_settings() -> Settings:
    """Membaca konfigurasi terbaru dari environment variables."""
    load_environment()
    raw_origins = os.environ.get("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())
    default_bf16 = Path.home() / ".cache" / "motorec_indobert_bf16"
    raw_bf16 = os.environ.get("LOCAL_BF16_DIR", "").strip()
    return Settings(
        app_env=os.environ.get("APP_ENV", "development"),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8000")),
        cors_origins=origins,
        bert_model_name=os.environ.get("BERT_MODEL_NAME", "indobenchmark/indobert-base-p1"),
        force_fallback=os.environ.get("MOTOREC_FORCE_FALLBACK", "0").strip().lower() in {"1", "true", "yes"},
        local_bf16_dir=Path(raw_bf16) if raw_bf16 else default_bf16,
        data_dir=BASE_DIR / "data",
        static_dir=BASE_DIR / "static",
        cache_dir=_resolve_path(os.environ.get("CACHE_DIR"), BASE_DIR / "cache"),
        db_path=_resolve_path(os.environ.get("DB_PATH"), BASE_DIR / "data" / "chatbot_logs.db"),
        openblas_num_threads=os.environ.get("OPENBLAS_NUM_THREADS", "1"),
        omp_num_threads=os.environ.get("OMP_NUM_THREADS", "2"),
        mkl_num_threads=os.environ.get("MKL_NUM_THREADS", "2"),
        numexpr_num_threads=os.environ.get("NUMEXPR_NUM_THREADS", "1"),
        tokenizers_parallelism=os.environ.get("TOKENIZERS_PARALLELISM", "false"),
    )


settings = get_settings()
