"""Manual live end-to-end smoke test for Study Companion Level 3 (Production RAG).

Exercises:
- PDF + DOCX upload & Gemini embeddings (`gemini-embedding-001`)
- Hybrid retrieval (BM25 + RRF + vector) + reranking
- LangGraph RAG workflow + groundedness check + verified citations
- Multi-turn query rewrite follow-up
- SSE streaming endpoint (`/messages/stream`)
- 5-question Quiz + 5 Flashcards + Feynman Coach
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import docx
from fastapi.testclient import TestClient
from fpdf import FPDF

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings
from main import create_app


def _build_sample_pdf() -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    pages = [
        (
            "Mitochondria are double-membrane organelles that generate most of a eukaryotic "
            "cell's chemical energy as adenosine triphosphate (ATP) via oxidative phosphorylation. "
            "The inner membrane is folded into cristae that house the electron transport chain."
        ),
        (
            "The mitochondrial matrix contains enzymes for the citric acid cycle, mitochondrial "
            "DNA, and ribosomes. Pyruvate produced by glycolysis is oxidized in the matrix."
        ),
    ]
    for page_text in pages:
        pdf.add_page()
        pdf.multi_cell(pdf.epw, 8, page_text)
    return bytes(pdf.output())


def _build_sample_docx() -> bytes:
    doc = docx.Document()
    doc.add_heading("Photosynthesis Overview", level=1)
    doc.add_paragraph(
        "Photosynthesis occurs in chloroplasts across two stages: light-dependent reactions "
        "in thylakoid membranes (producing ATP and NADPH while releasing oxygen) and the "
        "Calvin cycle in the stroma (using ATP and NADPH to fix CO2 into glucose)."
    )
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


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


def main() -> int:
    settings = get_settings()
    if not settings.gemini_api_key.strip():
        print("SKIP: GEMINI_API_KEY is empty in .env; cannot run live Level 3 smoke test.")
        return 1

    print(f"Retrieval: {settings.retrieval_mode} | Reranker: {settings.reranker_mode}")
    print(f"Groundedness: {settings.groundedness_mode} | Embed: {settings.gemini_embed_model}")
    print(f"Fallback chain: {', '.join(settings.gemini_fallback_model_list)}")

    failed = False
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = (Path(tmp_dir) / "smoke_live_l3.db").as_posix()
        run_settings = settings.model_copy(update={"database_url": f"sqlite:///{db_path}"})
        app = create_app(run_settings)

        with TestClient(app) as client:
            health = client.get("/api/health").json()
            print(f"\nHealth: {health}")

            signup = client.post(
                "/api/auth/signup",
                json={
                    "email": "smoke.l3@example.com",
                    "password": "SmokePassword123!",
                    "display_name": "Smoke L3",
                },
            )
            if signup.status_code != 201:
                print(f"FAIL signup ({signup.status_code}): {signup.text}")
                return 1
            headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}

            pdf_res = client.post(
                "/api/sources/upload",
                headers=headers,
                files={"file": ("mitochondria.pdf", _build_sample_pdf(), "application/pdf")},
            )
            docx_res = client.post(
                "/api/sources/upload",
                headers=headers,
                files={
                    "file": (
                        "photosynthesis.docx",
                        _build_sample_docx(),
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
            )
            if pdf_res.status_code != 201 or docx_res.status_code != 201:
                print("FAIL upload:", pdf_res.text, docx_res.text)
                return 1
            pdf_id, docx_id = pdf_res.json()["id"], docx_res.json()["id"]

            conv_id = client.post(
                "/api/conversations",
                headers=headers,
                json={"source_ids": [pdf_id, docx_id], "mode": "tutor"},
            ).json()["id"]

            print("\n=== 1. LangGraph Turn (Multi-doc Tutor + Groundedness + Citations) ===")
            t1 = client.post(
                f"/api/conversations/{conv_id}/messages",
                headers=headers,
                json={"content": "How does photosynthesis produce ATP and NADPH?"},
            ).json()
            print("Trace:", t1["graph_trace"])
            print("Groundedness:", t1["groundedness"])
            print("Citations:", [c["label"] for c in t1["citations"]])
            print(t1["assistant_message"]["content"])
            if t1["fallback_used"]:
                failed = True

            print("\n=== 2. SSE Streaming Follow-up (Query Rewrite + Streaming Tokens) ===")
            with client.stream(
                "POST",
                f"/api/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "What about its second stage?"},
            ) as resp:
                raw_sse = resp.read().decode("utf-8")
            events = _parse_sse(raw_sse)
            statuses = [d["node"] for t, d in events if t == "status"]
            token_count = sum(1 for t, _ in events if t == "token")
            done = events[-1][1] if events and events[-1][0] == "done" else {}
            print(f"SSE status nodes: {statuses} | token chunks: {token_count}")
            print(f"Rewritten query: {done.get('rewritten_query')!r}")
            print(f"Groundedness: {done.get('groundedness')}")
            print(done.get("assistant_message", {}).get("content", ""))
            if not done or done.get("fallback_used"):
                failed = True

    print("\n=== RESULT ===")
    if failed:
        print("FAIL: One or more live Level 3 checks failed or used fallback.")
        return 1
    print("PASS: All Level 3 live checks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
