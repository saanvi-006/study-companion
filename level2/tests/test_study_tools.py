"""Milestone 5 tests for quiz, flashcards, artifact caching, slash commands, and isolation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pytest import raises

from config import Settings
from llm import (
    FakeLLMClient,
    GeminiClient,
    LLMOverloadedError,
    LLMStructuredOutputError,
    LLMUnavailableError,
)
from main import create_app
from schemas import QuizPayload


def _auth_headers(client: TestClient, email: str = "quiz.user@example.com") -> dict[str, str]:
    res = client.post(
        "/api/auth/signup",
        json={"email": email, "password": "StrongPassword123!", "display_name": "QuizUser"},
    )
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _create_source(client: TestClient, headers: dict[str, str]) -> str:
    notes = (
        "The circulatory system transports oxygen, nutrients, and hormones throughout the body. "
        "Arteries carry blood away from the heart while veins return blood to the heart."
    )
    res = client.post("/api/sources", headers=headers, json={"title": "Anatomy", "raw_text": notes})
    assert res.status_code == 201
    return res.json()["id"]


def test_quiz_and_flashcard_generation_with_caching(
    client: TestClient,
    fake_llm: FakeLLMClient,
) -> None:
    headers = _auth_headers(client)
    src_id = _create_source(client, headers)

    q1 = client.post(f"/api/sources/{src_id}/quiz", headers=headers, json={"count": 4})
    assert q1.status_code == 200
    assert q1.json()["cached"] is False
    assert q1.json()["artifact_type"] == "quiz"
    assert len(q1.json()["payload_json"]["questions"]) == 2
    assert len(q1.json()["citations"]) >= 1
    assert sum(1 for c in fake_llm.calls if c["method"] == "generate_structured") == 1

    # Identical request hits DB cache with 0 new structured generation calls
    q2 = client.post(f"/api/sources/{src_id}/quiz", headers=headers, json={"count": 4})
    assert q2.status_code == 200
    assert q2.json()["cached"] is True
    assert q2.json()["id"] == q1.json()["id"]
    assert sum(1 for c in fake_llm.calls if c["method"] == "generate_structured") == 1

    f1 = client.post(
        f"/api/sources/{src_id}/flashcards",
        headers=headers,
        json={"count": 3, "topic": "blood vessels"},
    )
    assert f1.status_code == 200
    assert f1.json()["cached"] is False
    assert f1.json()["artifact_type"] == "flashcards"
    assert sum(1 for c in fake_llm.calls if c["method"] == "generate_structured") == 2

    listed = client.get(f"/api/artifacts?source_id={src_id}", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 2


def test_slash_commands_in_chat_create_artifacts_and_handle_failure(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="slash-cmd-secret-at-least-32-bytes-long",
        database_url=f"sqlite:///{(tmp_path / 'slash.db').as_posix()}",
    )
    fake_llm = FakeLLMClient()
    app = create_app(settings, llm_client=fake_llm)

    with TestClient(app) as c:
        headers = _auth_headers(c)
        src_id = _create_source(c, headers)
        conv_id = c.post("/api/conversations", headers=headers, json={"source_id": src_id}).json()[
            "id"
        ]

        quiz_turn = c.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "/quiz arteries"},
        )
        assert quiz_turn.status_code == 200
        q_body = quiz_turn.json()
        assert q_body["fallback_used"] is False
        assert q_body["artifact"]["artifact_type"] == "quiz"

        fc_turn = c.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "/flashcards"},
        )
        assert fc_turn.status_code == 200
        assert fc_turn.json()["artifact"]["artifact_type"] == "flashcards"

        # Simulate LLM outage on a new /quiz topic -> friendly fallback in chat
        fake_llm.fail_with = LLMUnavailableError("service down")
        fail_turn = c.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "/quiz veins"},
        )
        assert fail_turn.status_code == 200
        assert fail_turn.json()["fallback_used"] is True
        assert fail_turn.json()["artifact"] is None


def test_gemini_structured_output_retries_once_then_fails_cleanly() -> None:
    settings = Settings(_env_file=None, gemini_api_key="fake-key-for-unit-test")
    client = GeminiClient(settings, max_retries=0)
    calls = {"count": 0}

    def malformed_then_valid(**_kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return SimpleNamespace(text="{not valid json")
        return SimpleNamespace(
            text=(
                '{"title":"Recovered Quiz","questions":[{"question":"Q1?",'
                '"question_type":"short_answer","options":[],"correct_answer":"A1",'
                '"explanation":"Because."}]}'
            )
        )

    client._client = SimpleNamespace(models=SimpleNamespace(generate_content=malformed_then_valid))
    parsed = client.generate_structured(system_prompt="s", user_prompt="u", schema=QuizPayload)
    assert parsed.title == "Recovered Quiz"
    assert calls["count"] == 2

    # Persistent malformed output raises LLMStructuredOutputError after 2 attempts
    client._client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **_kw: SimpleNamespace(text="bad json"))
    )
    with raises(LLMStructuredOutputError):
        client.generate_structured(system_prompt="s", user_prompt="u", schema=QuizPayload)


def test_artifact_isolation_and_delete(client: TestClient) -> None:
    headers_a = _auth_headers(client, "alice.art@example.com")
    headers_b = _auth_headers(client, "bob.art@example.com")
    src_b = _create_source(client, headers_b)

    art_b = client.post(f"/api/sources/{src_b}/quiz", headers=headers_b, json={"count": 3})
    assert art_b.status_code == 200
    art_id = art_b.json()["id"]

    # User A cannot generate on User B's source, list, or delete User B's artifact
    assert client.post(f"/api/sources/{src_b}/quiz", headers=headers_a).status_code == 404
    assert client.get("/api/artifacts", headers=headers_a).json() == []
    assert client.delete(f"/api/artifacts/{art_id}", headers=headers_a).status_code == 404

    assert client.delete(f"/api/artifacts/{art_id}", headers=headers_b).status_code == 200
    assert client.get("/api/artifacts", headers=headers_b).json() == []


def test_study_tool_all_models_overloaded_returns_503_with_message(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="overload-tool-secret-at-least-32-bytes",
        database_url=f"sqlite:///{(tmp_path / 'overload_tool.db').as_posix()}",
    )
    fake_llm = FakeLLMClient()
    app = create_app(settings, llm_client=fake_llm)

    with TestClient(app) as c:
        headers = _auth_headers(c)
        src_id = _create_source(c, headers)
        fake_llm.fail_with = LLMOverloadedError("All models are overloaded. Tried: m1=503.")
        res = c.post(f"/api/sources/{src_id}/quiz", headers=headers, json={"count": 3})
        assert res.status_code == 503
        assert "All models are overloaded" in res.json()["detail"]
