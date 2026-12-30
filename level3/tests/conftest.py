"""Shared pytest fixtures for Level 1 tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from config import Settings
from llm import FakeLLMClient
from main import create_app


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings backed by a temporary SQLite database."""
    db_file = tmp_path / "test_study_companion.db"
    return Settings(
        _env_file=None,
        gemini_api_key="test-fake-key",
        secret_key="test-secret-key-for-unit-tests-only",
        database_url=f"sqlite:///{db_file.as_posix()}",
        # Lower threshold for deterministic bag-of-words FakeLLMClient vectors in offline tests.
        rag_min_score=0.05,
    )


@pytest.fixture
def fake_llm() -> FakeLLMClient:
    """Return a fresh FakeLLMClient for offline tests."""
    return FakeLLMClient()


@pytest.fixture
def client(test_settings: Settings, fake_llm: FakeLLMClient) -> TestClient:
    """Return a FastAPI TestClient with an initialized test database and fake LLM."""
    app = create_app(test_settings, llm_client=fake_llm)
    with TestClient(app) as test_client:
        yield test_client
