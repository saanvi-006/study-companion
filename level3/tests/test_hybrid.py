"""Unit tests for BM25 tokenization, RRF fusion math, hybrid rescue, and isolation."""

from __future__ import annotations

from pathlib import Path

from config import Settings
from llm import FakeLLMClient
from models import Source, User, create_db_engine, create_session_factory, init_db
from rag.chunker import chunk_segments
from rag.extractors import ExtractedSegment
from rag.faiss_store import FAISS_AVAILABLE, FAISSVectorStore
from rag.hybrid import bm25_search, hybrid_search, reciprocal_rank_fusion, tokenize_for_bm25
from rag.retriever import retrieve_cited_chunks
from rag.vector_store import RetrievedChunk, SQLiteNumpyVectorStore


def _chunk(cid: str, title: str = "doc") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        source_id=f"src-{cid}",
        source_title=title,
        filename=None,
        chunk_index=0,
        content=f"content {cid}",
        token_estimate=5,
        page_start=1,
        page_end=1,
        section_heading=None,
        score=0.5,
    )


def test_tokenize_for_bm25_preserves_codes_and_subparts() -> None:
    tokens = tokenize_for_bm25("Check ERR_QUOTA_429 and RFC-7519 for JWT tokens.")
    assert "err_quota_429" in tokens
    assert "quota" in tokens
    assert "429" in tokens
    assert "rfc-7519" in tokens
    assert "7519" in tokens


def test_reciprocal_rank_fusion_math_prefers_consensus() -> None:
    a, b, c = _chunk("A"), _chunk("B"), _chunk("C")
    fused = reciprocal_rank_fusion([[a, b], [c, a]], rrf_k=60, weights=[1.0, 1.0], top_k=3)
    assert [item.chunk_id for item in fused] == ["A", "C", "B"]
    assert fused[0].score == round(1 / 61 + 1 / 62, 6)
    assert fused[1].score == round(1 / 61, 6)
    assert fused[2].score == round(1 / 62, 6)


def test_hybrid_search_rescues_exact_term_and_enforces_isolation(tmp_path: Path) -> None:
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'hybrid.db').as_posix()}")
    init_db(engine)
    factory = create_session_factory(engine)
    llm = FakeLLMClient()
    store = FAISSVectorStore() if FAISS_AVAILABLE else SQLiteNumpyVectorStore()

    with factory() as db:
        ua = User(email="hyb-a@example.com", password_hash="x", display_name="A")
        ub = User(email="hyb-b@example.com", password_hash="x", display_name="B")
        db.add_all([ua, ub])
        db.flush()

        docs = [
            ("jwt", "Standard RFC-7519 defines signed JSON Web Tokens with expiry claims."),
            ("bio", "Mitochondria synthesize ATP energy molecules via oxidative phosphorylation."),
            ("err", "Code ERR_QUOTA_429 means rate limit exceeded and requires backoff."),
        ]
        sids: list[str] = []
        for title, text in docs:
            src = Source(
                user_id=ua.id,
                title=title,
                raw_text=text,
                content_hash=title,
                char_count=len(text),
                estimated_tokens=len(text) // 4,
                strategy="rag",
                embedding_model="test-emb",
                embedding_dim=64,
            )
            db.add(src)
            db.flush()
            chunks = chunk_segments([ExtractedSegment(text=text)])
            vecs = llm.embed([c.content for c in chunks], output_dimensionality=64)
            store.upsert_chunks(
                db,
                user_id=ua.id,
                source_id=src.id,
                chunks=chunks,
                vectors=vecs,
                embedding_model="test-emb",
                embedding_dim=64,
            )
            sids.append(src.id)
        db.commit()

        # Exact-code query with zero vector (simulating dense miss): hybrid still rescues via BM25!
        hits = hybrid_search(
            db,
            user_id=ua.id,
            source_ids=sids,
            query="ERR_QUOTA_429",
            query_vector=[0.0] * 64,
            vector_store=store,
            embedding_model="test-emb",
            embedding_dim=64,
            top_k=3,
            min_score=0.25,
            mode="hybrid",
        )
        assert hits and hits[0].source_title == "err"

        # User B gets zero results even with BM25-only search.
        assert bm25_search(db, user_id=ub.id, source_ids=sids, query="RFC-7519", top_k=3) == []

        # mode="bm25" skips embedding API calls completely.
        embeds_before = sum(1 for c in llm.calls if c["method"] == "embed")
        settings = Settings(
            _env_file=None,
            gemini_embed_model="test-emb",
            gemini_embed_dim=64,
            retrieval_mode="bm25",
        )
        bm25_hits = retrieve_cited_chunks(
            db=db,
            user_id=ua.id,
            source_ids=sids,
            query="RFC-7519",
            settings=settings,
            llm_client=llm,
            vector_store=store,
        )
        assert bm25_hits and bm25_hits[0].chunk.source_title == "jwt"
        assert sum(1 for c in llm.calls if c["method"] == "embed") == embeds_before
    engine.dispose()
