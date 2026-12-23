"""Milestone 8 tests: Level 1 end-to-end journey, prompt structure, and security checks."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import pytest
from fastapi.testclient import TestClient

from config import Settings
from llm import PROMPTS_DIR, load_prompt


def test_full_level1_e2e_journey(client: TestClient) -> None:
    """Verify the full Level 1 acceptance workflow from signup to account deletion."""
    # 1. Sign up
    signup = client.post(
        "/api/auth/signup",
        json={
            "email": "e2e.student@example.com",
            "password": "E2ePassword123!",
            "display_name": "E2E Student",
        },
    )
    assert signup.status_code == 201
    token = signup.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # 2. Paste study notes
    notes = (
        "Photosynthesis occurs in chloroplasts across two stages: light-dependent reactions in "
        "thylakoid membranes (producing ATP and NADPH) and the Calvin cycle in the stroma "
        "(fixing carbon dioxide into glucose)."
    )
    source = client.post(
        "/api/sources",
        headers=headers,
        json={"title": "Photosynthesis Notes", "raw_text": notes},
    )
    assert source.status_code == 201
    source_id = source.json()["id"]

    # 3. Chat in Tutor mode
    conv = client.post(
        "/api/conversations",
        headers=headers,
        json={"source_id": source_id, "mode": "tutor"},
    )
    assert conv.status_code == 201
    conv_id = conv.json()["id"]

    tutor_turn = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Where does the Calvin cycle take place?"},
    )
    assert tutor_turn.status_code == 200
    assert tutor_turn.json()["fallback_used"] is False

    # 4. Generate quiz and flashcards
    quiz = client.post(f"/api/sources/{source_id}/quiz", headers=headers, json={"count": 3})
    assert quiz.status_code == 200
    quiz_id = quiz.json()["id"]

    cards = client.post(f"/api/sources/{source_id}/flashcards", headers=headers, json={"count": 3})
    assert cards.status_code == 200

    # 5. Switch to Feynman coach and explain
    switched = client.patch(
        f"/api/conversations/{conv_id}",
        headers=headers,
        json={"mode": "feynman"},
    )
    assert switched.status_code == 200
    feynman_turn = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Light energy makes ATP and NADPH, then the Calvin cycle builds sugar."},
    )
    assert feynman_turn.status_code == 200
    assert feynman_turn.json()["mode"] == "feynman"

    # 6. Export in all three formats (MD, PDF, DOCX)
    for fmt in ("md", "pdf", "docx"):
        exp = client.post(
            "/api/export",
            headers=headers,
            json={"format": fmt, "target_type": "conversation", "conversation_id": conv_id},
        )
        assert exp.status_code == 200
        if fmt == "pdf":
            assert exp.content.startswith(b"%PDF-")
        elif fmt == "docx":
            parsed = docx.Document(io.BytesIO(exp.content))
            assert len(parsed.paragraphs) >= 2
        else:
            assert b"Photosynthesis" in exp.content or b"Student" in exp.content

    art_pdf = client.post(
        "/api/export",
        headers=headers,
        json={"format": "pdf", "target_type": "artifact", "artifact_id": quiz_id},
    )
    assert art_pdf.status_code == 200
    assert art_pdf.content.startswith(b"%PDF-")

    # 7. Delete account cleanly
    deleted = client.request(
        "DELETE",
        "/api/settings/account",
        headers=headers,
        json={"current_password": "E2ePassword123!"},
    )
    assert deleted.status_code == 200
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_security_headers_and_secret_redaction(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.headers.get("x-content-type-options") == "nosniff"
    assert res.headers.get("x-frame-options") == "DENY"
    assert res.headers.get("referrer-policy") == "no-referrer"

    settings = Settings(
        _env_file=None,
        gemini_api_key="AIzaSySuperSecretFakeKey123456",
        secret_key="super-secret-jwt-signing-key-value",
    )
    rendered = repr(settings)
    assert "AIzaSySuperSecretFakeKey123456" not in rendered
    assert "super-secret-jwt-signing-key-value" not in rendered


def test_production_rejects_placeholder_or_short_secret_key() -> None:
    for weak_secret in (
        "",
        "short-secret",
        "dev-insecure-secret-change-me",
        "change-me-to-a-long-random-secret-in-production",
        "change-me-some-other-placeholder-value-long-enough",
    ):
        with pytest.raises(ValueError, match="SECRET_KEY"):
            Settings(_env_file=None, app_env="production", secret_key=weak_secret)

    strong = Settings(
        _env_file=None,
        app_env="production",
        secret_key="x" * 48,
    )
    assert strong.app_env == "production"


def test_all_prompt_files_versioned_and_have_injection_guard() -> None:
    expected_prompts = [
        "digest_section.md",
        "input_quality.md",
        "tutor.md",
        "feynman_coach.md",
        "quiz.md",
        "flashcards.md",
        "conversation_summary.md",
    ]
    for name in expected_prompts:
        raw = Path(PROMPTS_DIR / name).read_text(encoding="utf-8")
        assert raw.startswith("---"), f"{name} missing version header"
        assert "version:" in raw
        body = load_prompt(name)
        assert "# Role" in body
        assert "# Task" in body
        assert "# Constraints" in body
        assert "untrusted" in body.lower()
