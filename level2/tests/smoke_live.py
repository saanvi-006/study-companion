"""Manual live end-to-end smoke test for Study Companion Level 2 (Document RAG).

Not collected by default `pytest` (filename does not start with `test_`).
Creates real in-memory PDF and DOCX files, uploads them through the live FastAPI
routes using Gemini embeddings (`gemini-embedding-001`) and the 5-model non-lite
failover chain, verifies multi-document RAG citations, 5-question quiz, 5 flashcards,
and Feynman coach mode against a temporary SQLite database.

Run manually from `level2/`:

    .\\.venv\\Scripts\\python.exe tests\\smoke_live.py
"""

from __future__ import annotations

import io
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


def _print_citations(citations: list[dict]) -> None:
    if not citations:
        print("  Citations: (none verified)")
        return
    print("  Verified citations:")
    for c in citations:
        src = c.get("filename") or c.get("source_title")
        print(f"    [{c['label']}] {src} ({c['location']}, score={c['score']})")


def _print_quiz(payload: dict) -> None:
    print(f"Quiz title: {payload.get('title')!r}")
    for idx, q in enumerate(payload.get("questions", []), 1):
        print(f"\n  Q{idx} [{q.get('question_type')}]: {q.get('question')}")
        for opt in q.get("options", []):
            print(f"    - {opt}")
        print(f"    Answer: {q.get('correct_answer')}")
        print(f"    Explanation: {q.get('explanation')}")


def _print_flashcards(payload: dict) -> None:
    print(f"Flashcard deck: {payload.get('title')!r}")
    for idx, card in enumerate(payload.get("cards", []), 1):
        print(f"\n  Card {idx}:")
        print(f"    Front: {card.get('front')}")
        print(f"    Back: {card.get('back')}")
        if card.get("hint"):
            print(f"    Hint: {card.get('hint')}")


def main() -> int:
    settings = get_settings()
    if not settings.gemini_api_key.strip():
        print("SKIP: GEMINI_API_KEY is empty in .env; cannot run live Level 2 smoke test.")
        return 1

    print(f"Embedding model: {settings.gemini_embed_model} (dim={settings.gemini_embed_dim})")
    print(f"Fast model: {settings.gemini_model_fast}")
    print(f"Strong model: {settings.gemini_model_strong}")
    print(f"Fallback chain: {', '.join(settings.gemini_fallback_model_list)}")

    failed = False
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = (Path(tmp_dir) / "smoke_live_l2.db").as_posix()
        run_settings = settings.model_copy(update={"database_url": f"sqlite:///{db_path}"})
        app = create_app(run_settings)

        with TestClient(app) as client:
            llm_client = client.app.state.llm_client

            print("\n=== 1. POST /api/auth/signup ===")
            signup = client.post(
                "/api/auth/signup",
                json={
                    "email": "smoke.l2@example.com",
                    "password": "SmokePassword123!",
                    "display_name": "Smoke L2",
                },
            )
            if signup.status_code != 201:
                print(f"FAIL ({signup.status_code}): {signup.text}")
                return 1
            headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
            print("OK: Signed up temporary user.")

            print("\n=== 2. POST /api/sources/upload (PDF + DOCX) ===")
            pdf_res = client.post(
                "/api/sources/upload",
                headers=headers,
                files={"file": ("mitochondria.pdf", _build_sample_pdf(), "application/pdf")},
            )
            if pdf_res.status_code != 201:
                print(f"FAIL PDF ({pdf_res.status_code}): {pdf_res.text}")
                return 1
            pdf_id = pdf_res.json()["id"]
            print(
                f"OK PDF: pages={pdf_res.json()['page_count']}, "
                f"chunks={pdf_res.json()['chunk_count']}"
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
            if docx_res.status_code != 201:
                print(f"FAIL DOCX ({docx_res.status_code}): {docx_res.text}")
                return 1
            docx_id = docx_res.json()["id"]
            print(f"OK DOCX: chunks={docx_res.json()['chunk_count']}")

            print("\n=== 3. GET /api/sources/{id}/chunks ===")
            chunks = client.get(f"/api/sources/{pdf_id}/chunks", headers=headers)
            print(f"Status: {chunks.status_code} | total={chunks.json().get('total')}")
            if chunks.status_code != 200 or chunks.json().get("total", 0) < 2:
                failed = True

            print("\n=== 4. Multi-doc RAG Tutor Chat ===")
            conv = client.post(
                "/api/conversations",
                headers=headers,
                json={"source_ids": [pdf_id, docx_id], "mode": "tutor"},
            )
            if conv.status_code != 201:
                print(f"FAIL ({conv.status_code}): {conv.text}")
                return 1
            conv_id = conv.json()["id"]

            tutor = client.post(
                f"/api/conversations/{conv_id}/messages",
                headers=headers,
                json={
                    "content": (
                        "Compare how ATP is produced in mitochondria versus chloroplasts, "
                        "with citations."
                    )
                },
            )
            if tutor.status_code != 200:
                print(f"FAIL ({tutor.status_code}): {tutor.text}")
                failed = True
            else:
                body = tutor.json()
                model_used = getattr(llm_client, "last_model_used", None)
                print(
                    f"Status: 200 | fallback_used={body['fallback_used']} | "
                    f"retrieved={body['retrieved_chunk_count']} | model={model_used}"
                )
                print(body["assistant_message"]["content"])
                _print_citations(body["citations"])
                if body["fallback_used"] or not body["citations"]:
                    failed = True

            print("\n=== 5. Quiz (POST /api/sources/{pdf_id}/quiz, count=5) ===")
            quiz_res = client.post(
                f"/api/sources/{pdf_id}/quiz",
                headers=headers,
                json={"count": 5},
            )
            if quiz_res.status_code != 200:
                print(f"FAIL ({quiz_res.status_code}): {quiz_res.json().get('detail')}")
                failed = True
            else:
                quiz_body = quiz_res.json()
                model_used = getattr(llm_client, "last_model_used", None)
                print(f"Status: 200 | cached={quiz_body['cached']} | model={model_used}")
                _print_quiz(quiz_body["payload_json"])
                _print_citations(quiz_body["citations"])
                if len(quiz_body["payload_json"].get("questions", [])) != 5:
                    print("FAIL: Expected exactly 5 quiz questions.")
                    failed = True

            print("\n=== 6. Flashcards (POST /api/sources/{docx_id}/flashcards, count=5) ===")
            fc_res = client.post(
                f"/api/sources/{docx_id}/flashcards",
                headers=headers,
                json={"count": 5},
            )
            if fc_res.status_code != 200:
                print(f"FAIL ({fc_res.status_code}): {fc_res.json().get('detail')}")
                failed = True
            else:
                fc_body = fc_res.json()
                model_used = getattr(llm_client, "last_model_used", None)
                print(f"Status: 200 | cached={fc_body['cached']} | model={model_used}")
                _print_flashcards(fc_body["payload_json"])
                _print_citations(fc_body["citations"])
                if len(fc_body["payload_json"].get("cards", [])) != 5:
                    print("FAIL: Expected exactly 5 flashcards.")
                    failed = True

            print("\n=== 7. Feynman Coach (mode=feynman) ===")
            client.patch(f"/api/conversations/{conv_id}", headers=headers, json={"mode": "feynman"})
            feynman = client.post(
                f"/api/conversations/{conv_id}/messages",
                headers=headers,
                json={
                    "content": (
                        "Chloroplasts use the Calvin cycle directly with sunlight while "
                        "mitochondria make ATP only inside the matrix."
                    )
                },
            )
            if feynman.status_code != 200:
                print(f"FAIL ({feynman.status_code}): {feynman.text}")
                failed = True
            else:
                body = feynman.json()
                model_used = getattr(llm_client, "last_model_used", None)
                print(
                    f"Status: 200 | fallback_used={body['fallback_used']} | "
                    f"retrieved={body['retrieved_chunk_count']} | model={model_used}"
                )
                print(body["assistant_message"]["content"])
                _print_citations(body["citations"])
                if body["fallback_used"]:
                    failed = True

    print("\n=== RESULT ===")
    if failed:
        print("FAIL: One or more Level 2 live checks failed.")
        return 1
    print("PASS: All Level 2 live RAG checks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
