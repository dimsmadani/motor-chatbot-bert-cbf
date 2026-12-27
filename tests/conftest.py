"""Pytest fixtures for MotoRec: isolated SQLite DB, temp cache, and fast deterministic fallback mode."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@pytest.fixture(scope="session")
def motors_data() -> list[dict]:
    with open(ROOT_DIR / "data" / "motors.json", "r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def motorec_app(tmp_path_factory):
    """Load MotoRec FastAPI app once per session with isolated temp DB/cache and fallback NLU."""
    tmp = tmp_path_factory.mktemp("motorec_test")
    mp = pytest.MonkeyPatch()
    mp.setenv("MOTOREC_FORCE_FALLBACK", "1")
    mp.setenv("CACHE_DIR", str(tmp / "cache"))
    mp.setenv("DB_PATH", str(tmp / "chatbot_logs.db"))

    import app.config as cfg

    importlib.reload(cfg)
    import app.bert_engine as bert_mod

    importlib.reload(bert_mod)
    import app.main as main_mod

    importlib.reload(main_mod)
    yield main_mod
    mp.undo()


@pytest.fixture(scope="session")
def client(motorec_app):
    with TestClient(motorec_app.app) as c:
        yield c
