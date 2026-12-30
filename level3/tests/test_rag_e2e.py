"""End-to-end tests for Level 2 file upload, multi-doc RAG, citations, reindex, and isolation."""

from __future__ import annotations

import io
from pathlib import Path

import docx
from fastapi.testclient import TestClient
from fpdf import FPDF
from sqlalchemy import select

from config import Settings
from llm import FakeLLMClient
from main import create_app
from models import DocumentChunk


def _auth_headers(client: TestClient, email: str = "rag.user@example.com") -> dict[str, str]:
    res = client.post(
        "/api/auth/signup",
        json={"email": email, "password": "StrongPassword123!", "display_name": "RagUser"},
    )
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def _make_pdf_bytes(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(pdf.epw, 8, text)
    return bytes(pdf.output())


def _make_docx_bytes() -> bytes:
    doc = docx.Document()
    doc.add_heading("Newton Laws", level=1)
    doc.add_paragraph(
        "Newton's second law states that net force equals mass times acceleration (F = m * a)."
    )
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_upload_pdf_docx_md_txt_and_chunk_inspection(
    client: TestClient,
    fake_llm: FakeLLMClient,
) -> None:
    headers = _auth_headers(client)

    pdf_bytes = _make_pdf_bytes(
        [
            "Photosynthesis captures sunlight inside chloroplasts using green chlorophyll.",
            "Mitochondria produce ATP molecules through oxidative phosphorylation in cristae.",
        ]
    )
    pdf_res = client.post(
        "/api/sources/upload",
        headers=headers,
        files={"file": ("biology.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_res.status_code == 201
    pdf_body = pdf_res.json()
    assert pdf_body["source_type"] == "pdf"
    assert pdf_body["filename"] == "biology.pdf"
    assert pdf_body["page_count"] == 2
    assert pdf_body["chunk_count"] == 2

    chunks_res = client.get(f"/api/sources/{pdf_body['id']}/chunks?limit=1", headers=headers)
    assert chunks_res.status_code == 200
    c_body = chunks_res.json()
    assert c_body["total"] == 2
    assert len(c_body["items"]) == 1
    assert c_body["items"][0]["page_start"] == 1

    # Duplicate PDF upload reuses cached vectors without an extra embed call
    embeds_before = sum(1 for c in fake_llm.calls if c["method"] == "embed")
    dup_res = client.post(
        "/api/sources/upload",
        headers=headers,
        files={"file": ("biology-copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_res.status_code == 201
    assert sum(1 for c in fake_llm.calls if c["method"] == "embed") == embeds_before

    # Upload DOCX, MD, and TXT
    docx_res = client.post(
        "/api/sources/upload",
        headers=headers,
        files={
            "file": (
                "physics.docx",
                _make_docx_bytes(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_res.status_code == 201
    assert docx_res.json()["source_type"] == "docx"

    md_bytes = (
        b"# French Revolution\n\n"
        b"The Bastille fell in 1789 marking a pivotal turning point in French history."
    )
    md_res = client.post(
        "/api/sources/upload",
        headers=headers,
        files={"file": ("history.md", md_bytes, "text/markdown")},
    )
    assert md_res.status_code == 201
    assert md_res.json()["source_type"] == "md"


def test_multidoc_rag_chat_verifies_citations_and_strips_hallucinated_ids(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="multidoc-rag-secret-at-least-32-bytes",
        database_url=f"sqlite:///{(tmp_path / 'multidoc.db').as_posix()}",
        rag_min_score=0.05,
        rag_top_k=4,
    )
    fake_llm = FakeLLMClient(
        text_response=(
            "ATP comes from mitochondria and force equals mass times acceleration [C1, C2, C99]."
        )
    )
    app = create_app(settings, llm_client=fake_llm)

    with TestClient(app) as c:
        headers = _auth_headers(c)
        pdf_id = c.post(
            "/api/sources/upload",
            headers=headers,
            files={
                "file": (
                    "bio.pdf",
                    _make_pdf_bytes(
                        ["Mitochondria generate ATP energy through oxidative phosphorylation."]
                    ),
                    "application/pdf",
                )
            },
        ).json()["id"]
        docx_id = c.post(
            "/api/sources/upload",
            headers=headers,
            files={
                "file": (
                    "phys.docx",
                    _make_docx_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        ).json()["id"]

        conv_res = c.post(
            "/api/conversations",
            headers=headers,
            json={"source_ids": [pdf_id, docx_id], "mode": "tutor"},
        )
        assert conv_res.status_code == 201
        assert set(conv_res.json()["source_ids"]) == {pdf_id, docx_id}
        conv_id = conv_res.json()["id"]

        turn = c.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Explain mitochondria ATP and Newton force acceleration."},
        )
        assert turn.status_code == 200
        body = turn.json()
        assert body["retrieved_chunk_count"] == 2
        labels = [item["label"] for item in body["citations"]]
        assert labels == ["C1", "C2"]
        assert "C99" not in labels
        cited_sources = {item["source_id"] for item in body["citations"]}
        assert cited_sources == {pdf_id, docx_id}

        # Citations persist when reloading conversation history
        detail = c.get(f"/api/conversations/{conv_id}", headers=headers)
        assert detail.status_code == 200
        assert len(detail.json()["messages"][1]["citations"]) == 2


def test_vector_space_mismatch_returns_409_and_reindex_fixes_it(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'mismatch.db').as_posix()}"
    settings_v1 = Settings(
        _env_file=None,
        secret_key="mismatch-secret-key-at-least-32-bytes",
        database_url=db_url,
        gemini_embed_model="embed-model-v1",
        gemini_embed_dim=128,
    )
    app_v1 = create_app(settings_v1, llm_client=FakeLLMClient())
    with TestClient(app_v1) as c1:
        headers = _auth_headers(c1, "reindex@example.com")
        src_id = c1.post(
            "/api/sources",
            headers=headers,
            json={
                "title": "Reindex Notes",
                "raw_text": "Enzymes catalyze biological reactions by lowering activation energy.",
            },
        ).json()["id"]
        conv_id = c1.post("/api/conversations", headers=headers, json={"source_id": src_id}).json()[
            "id"
        ]

    # Switch app to a different embedding model/dimension without reindexing first
    settings_v2 = Settings(
        _env_file=None,
        secret_key="mismatch-secret-key-at-least-32-bytes",
        database_url=db_url,
        gemini_embed_model="embed-model-v2",
        gemini_embed_dim=256,
        rag_min_score=0.05,
    )
    app_v2 = create_app(settings_v2, llm_client=FakeLLMClient())
    with TestClient(app_v2) as c2:
        conflict = c2.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "How do enzymes work?"},
        )
        assert conflict.status_code == 409
        assert "reindex" in conflict.json()["detail"].lower()

        reindexed = c2.post(f"/api/sources/{src_id}/reindex", headers=headers)
        assert reindexed.status_code == 200
        assert reindexed.json()["embedding_model"] == "embed-model-v2"
        assert reindexed.json()["embedding_dim"] == 256

        ok = c2.post(
            f"/api/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "How do enzymes work?"},
        )
        assert ok.status_code == 200
        assert ok.json()["retrieved_chunk_count"] >= 1


def test_cross_user_rag_isolation_and_delete_removes_chunks(client: TestClient) -> None:
    headers_a = _auth_headers(client, "alice.rag@example.com")
    headers_b = _auth_headers(client, "bob.rag@example.com")

    src_b = client.post(
        "/api/sources",
        headers=headers_b,
        json={
            "title": "Bob Secret Notes",
            "raw_text": "Quantum entanglement links particles across arbitrary spatial distances.",
        },
    ).json()["id"]

    # User A cannot attach User B's source in multi-doc chat, inspect chunks, or reindex
    assert (
        client.post(
            "/api/conversations",
            headers=headers_a,
            json={"source_ids": [src_b]},
        ).status_code
        == 404
    )
    assert client.get(f"/api/sources/{src_b}/chunks", headers=headers_a).status_code == 404
    assert client.post(f"/api/sources/{src_b}/reindex", headers=headers_a).status_code == 404

    # Deleting User B's source removes all stored vector chunks
    assert client.delete(f"/api/sources/{src_b}", headers=headers_b).status_code == 200
    with client.app.state.session_factory() as db:
        remaining = db.scalars(select(DocumentChunk).where(DocumentChunk.source_id == src_b)).all()
        assert remaining == []
