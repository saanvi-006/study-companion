"""Tests for Phase 4 (LangGraph), Phase 5 (SSE streaming), and Phase 7 (Voice STT)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from config import Settings
from llm import FakeLLMClient, LLMOverloadedError
from main import create_app


def _auth_headers(client: TestClient, email: str = "l3.user@example.com") -> dict[str, str]:
    res = client.post(
        "/api/auth/signup",
        json={"email": email, "password": "StrongPassword123!", "display_name": "L3User"},
    )
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _seed(client: TestClient, headers: dict[str, str]) -> tuple[str, str]:
    notes = (
        "Mitochondria synthesize ATP energy molecules via oxidative phosphorylation in cristae. "
        "The mitochondrial matrix holds enzymes for the citric acid cycle."
    )
    src_id = client.post(
        "/api/sources", headers=headers, json={"title": "Mito", "raw_text": notes}
    ).json()["id"]
    conv_id = client.post(
        "/api/conversations", headers=headers, json={"source_id": src_id, "mode": "tutor"}
    ).json()["id"]
    return src_id, conv_id


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_type = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_type = line.removeprefix("event: ").strip()
            elif line.startswith("data: "):
                ev_data = line.removeprefix("data: ").strip()
        if ev_type and ev_data:
            events.append((ev_type, json.loads(ev_data)))
    return events


def test_langgraph_normal_turn_and_distress_branch(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="langgraph-test-secret-at-least-32-bytes",
        database_url=f"sqlite:///{(tmp_path / 'lg.db').as_posix()}",
        rag_min_score=0.05,
    )
    fake_llm = FakeLLMClient(
        text_response=("Mitochondria synthesize ATP via oxidative phosphorylation in cristae [C1].")
    )
    app = create_app(settings, llm_client=fake_llm)

    with TestClient(app) as c:
        headers = _auth_headers(c)
        _src_id, conv_id = _seed(c, headers)

        res = c.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "How do mitochondria synthesize ATP?"},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["graph_trace"] == [
            "classify_intent",
            "rewrite_query",
            "retrieve_and_rerank",
            "generate_answer",
            "check_groundedness",
            "verify_citations",
        ]
        assert body["groundedness"]["supported"] is True
        assert body["groundedness"]["score"] == 1.0
        assert len(body["citations"]) == 1

        distress = c.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "I feel hopeless and want to die."},
        )
        assert distress.status_code == 200
        assert distress.json()["graph_trace"] == ["classify_intent", "distress_response"]
        assert "988" in distress.json()["assistant_message"]["content"]


def test_langgraph_regenerates_once_when_groundedness_fails(tmp_path: Path) -> None:
    class _HallucinateOnceLLM(FakeLLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.gen_count = 0

        def generate(self, *, system_prompt: str, user_prompt: str, **kwargs) -> str:
            self.gen_count += 1
            if self.gen_count == 1:
                return "Mitochondria make 999 ATP molecules via magic crystals [C1]."
            assert "CORRECTION REQUIRED" in user_prompt
            return "Mitochondria synthesize ATP via oxidative phosphorylation in cristae [C1]."

    settings = Settings(
        _env_file=None,
        secret_key="regen-test-secret-at-least-32-bytes-long",
        database_url=f"sqlite:///{(tmp_path / 'regen.db').as_posix()}",
        rag_min_score=0.05,
        rag_max_regen_retries=1,
    )
    app = create_app(settings, llm_client=_HallucinateOnceLLM())
    with TestClient(app) as c:
        headers = _auth_headers(c)
        _src_id, conv_id = _seed(c, headers)
        res = c.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "How do mitochondria synthesize ATP?"},
        )
        assert res.status_code == 200
        body = res.json()
        assert "regen_retry" in body["graph_trace"]
        assert body["groundedness"]["supported"] is True
        assert "999" not in body["assistant_message"]["content"]


def test_sse_streaming_endpoint_emits_status_tokens_done_and_persists(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="sse-test-secret-at-least-32-bytes-long",
        database_url=f"sqlite:///{(tmp_path / 'sse.db').as_posix()}",
        rag_min_score=0.05,
    )
    fake_llm = FakeLLMClient(
        text_response=("Mitochondria synthesize ATP via oxidative phosphorylation in cristae [C1].")
    )
    app = create_app(settings, llm_client=fake_llm)

    with TestClient(app) as c:
        headers = _auth_headers(c)
        _src_id, conv_id = _seed(c, headers)
        with c.stream(
            "POST",
            f"/api/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "How do mitochondria synthesize ATP?"},
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            raw = resp.read().decode("utf-8")

        events = _parse_sse(raw)
        types = [t for t, _ in events]
        assert "status" in types
        assert "token" in types
        assert types[-1] == "done"

        done_payload = events[-1][1]
        assert done_payload["groundedness"]["supported"] is True
        assert len(done_payload["citations"]) == 1
        streamed_text = "".join(data["delta"] for t, data in events if t == "token")
        assert streamed_text == done_payload["assistant_message"]["content"]

        # Persisted in conversation history
        detail = c.get(f"/api/conversations/{conv_id}", headers=headers).json()
        assert len(detail["messages"]) == 2


def test_voice_transcribe_and_voice_rag_turn_and_validation(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="voice-test-secret-at-least-32-bytes-long",
        database_url=f"sqlite:///{(tmp_path / 'voice.db').as_posix()}",
        rag_min_score=0.05,
    )
    fake_llm = FakeLLMClient(
        text_response=("Mitochondria synthesize ATP via oxidative phosphorylation in cristae [C1].")
    )
    app = create_app(settings, llm_client=fake_llm)

    with TestClient(app) as c:
        headers = _auth_headers(c)
        _src_id, conv_id = _seed(c, headers)

        bad_ext = c.post(
            "/api/voice/transcribe",
            headers=headers,
            files={"file": ("clip.txt", b"not audio", "text/plain")},
        )
        assert bad_ext.status_code == 422

        empty = c.post(
            "/api/voice/transcribe",
            headers=headers,
            files={"file": ("clip.wav", b"", "audio/wav")},
        )
        assert empty.status_code == 422

        tr = c.post(
            "/api/voice/transcribe",
            headers=headers,
            files={"file": ("question.wav", b"RIFFfakewavdata", "audio/wav")},
        )
        assert tr.status_code == 200
        assert tr.json()["transcript"] == "Explain how mitochondria produce ATP."

        vturn = c.post(
            f"/api/conversations/{conv_id}/voice",
            headers=headers,
            files={"file": ("question.mp3", b"ID3fakemp3data", "audio/mp3")},
        )
        assert vturn.status_code == 200
        body = vturn.json()
        assert body["user_message"]["content"] == "Explain how mitochondria produce ATP."
        assert body["groundedness"]["supported"] is True
        assert "verify_citations" in body["graph_trace"]

        # Overloaded LLM returns clean 503 on transcribe endpoint
        fake_llm.fail_with = LLMOverloadedError("All models are overloaded")
        over = c.post(
            "/api/voice/transcribe",
            headers=headers,
            files={"file": ("q.wav", b"RIFFfake", "audio/wav")},
        )
        assert over.status_code == 503
        assert "All models are overloaded" in over.json()["detail"]

    # Disabled voice flag returns 503
    disabled_app = create_app(
        Settings(
            _env_file=None,
            secret_key="voice-off-secret-at-least-32-bytes-long",
            database_url=f"sqlite:///{(tmp_path / 'voice_off.db').as_posix()}",
            voice_enabled=False,
        ),
        llm_client=FakeLLMClient(),
    )
    with TestClient(disabled_app) as c2:
        h2 = _auth_headers(c2, "voff@example.com")
        res = c2.post(
            "/api/voice/transcribe",
            headers=h2,
            files={"file": ("q.wav", b"RIFFfake", "audio/wav")},
        )
        assert res.status_code == 503
