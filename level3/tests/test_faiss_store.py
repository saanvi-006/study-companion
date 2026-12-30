"""Unit tests for FAISSVectorStore parity, restart recovery, invalidation, and isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import Settings
from llm import FakeLLMClient
from main import _build_default_vector_store
from models import Source, User, create_db_engine, create_session_factory, init_db
from rag.chunker import chunk_segments
from rag.extractors import ExtractedSegment
from rag.faiss_store import FAISS_AVAILABLE, FAISS_UNAVAILABLE_REASON, FAISSVectorStore
from rag.vector_store import SQLiteNumpyVectorStore, VectorSpaceMismatchError


def _setup_db(tmp_path: Path):
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'faiss_test.db').as_posix()}")
    init_db(engine)
    return engine, create_session_factory(engine)


def _seed_source(db, llm: FakeLLMClient, store, user_id: str, title: str, text: str, dim: int = 64):
    src = Source(
        user_id=user_id,
        title=title,
        raw_text=text,
        content_hash=title,
        char_count=len(text),
        estimated_tokens=len(text) // 4,
        strategy="rag",
        embedding_model="test-emb",
        embedding_dim=dim,
    )
    db.add(src)
    db.flush()
    chunks = chunk_segments([ExtractedSegment(text=text)])
    vecs = llm.embed([c.content for c in chunks], output_dimensionality=dim)
    store.upsert_chunks(
        db,
        user_id=user_id,
        source_id=src.id,
        chunks=chunks,
        vectors=vecs,
        embedding_model="test-emb",
        embedding_dim=dim,
    )
    db.commit()
    return src.id


@pytest.mark.skipif(
    not FAISS_AVAILABLE,
    reason=FAISS_UNAVAILABLE_REASON or "FAISS native extension unavailable on this host",
)
def test_faiss_matches_sqlite_numpy_and_survives_cold_restart(tmp_path: Path) -> None:
    engine, factory = _setup_db(tmp_path)
    llm = FakeLLMClient()
    faiss_store = FAISSVectorStore()
    numpy_store = SQLiteNumpyVectorStore()

    with factory() as db:
        user = User(email="f1@example.com", password_hash="x", display_name="F1")
        db.add(user)
        db.flush()

        s1 = _seed_source(
            db, llm, faiss_store, user.id, "bio", "Mitochondria produce ATP via oxidation."
        )
        s2 = _seed_source(
            db, llm, faiss_store, user.id, "chem", "Chloroplasts absorb sunlight with chlorophyll."
        )
        s3 = _seed_source(
            db, llm, faiss_store, user.id, "phys", "Newton second law connects force and mass."
        )

        q_vec = llm.embed(["ATP mitochondria"], output_dimensionality=64)[0]
        f_hits = faiss_store.search(
            db,
            user_id=user.id,
            source_ids=[s1, s2, s3],
            query_vector=q_vec,
            embedding_model="test-emb",
            embedding_dim=64,
            top_k=3,
            min_score=0.05,
        )
        n_hits = numpy_store.search(
            db,
            user_id=user.id,
            source_ids=[s1, s2, s3],
            query_vector=q_vec,
            embedding_model="test-emb",
            embedding_dim=64,
            top_k=3,
            min_score=0.05,
        )
        assert [h.chunk_id for h in f_hits] == [h.chunk_id for h in n_hits]
        assert f_hits[0].source_id == s1
        assert faiss_store.cached_partition_count == 1

        # Subset filtering keeps only requested owned sources.
        sub_hits = faiss_store.search(
            db,
            user_id=user.id,
            source_ids=[s2, s3],
            query_vector=q_vec,
            embedding_model="test-emb",
            embedding_dim=64,
            top_k=3,
            min_score=0.0,
        )
        assert {h.source_id for h in sub_hits}.issubset({s2, s3})

        # Simulate container restart (ephemeral disk / RAM wiped): DB rebuilds index seamlessly.
        faiss_store.invalidate_all()
        assert faiss_store.cached_partition_count == 0
        rebuilt_hits = faiss_store.search(
            db,
            user_id=user.id,
            source_ids=[s1, s2, s3],
            query_vector=q_vec,
            embedding_model="test-emb",
            embedding_dim=64,
            top_k=1,
            min_score=0.05,
        )
        assert rebuilt_hits[0].source_id == s1
        assert faiss_store.cached_partition_count == 1
    engine.dispose()


@pytest.mark.skipif(
    not FAISS_AVAILABLE,
    reason=FAISS_UNAVAILABLE_REASON or "FAISS native extension unavailable on this host",
)
def test_faiss_isolation_invalidation_and_vector_mismatch(tmp_path: Path) -> None:
    engine, factory = _setup_db(tmp_path)
    llm = FakeLLMClient()
    store = FAISSVectorStore()

    with factory() as db:
        ua = User(email="a@example.com", password_hash="x", display_name="A")
        ub = User(email="b@example.com", password_hash="x", display_name="B")
        db.add_all([ua, ub])
        db.flush()

        sb = _seed_source(db, llm, store, ub.id, "secret", "Private quantum computing notes.")
        q_vec = llm.embed(["quantum computing"], output_dimensionality=64)[0]

        # User A cannot search User B's source even if passing its ID directly.
        leak = store.search(
            db,
            user_id=ua.id,
            source_ids=[sb],
            query_vector=q_vec,
            embedding_model="test-emb",
            embedding_dim=64,
            top_k=3,
            min_score=0.0,
        )
        assert leak == []

        # Querying with a different model/dimension raises VectorSpaceMismatchError.
        with pytest.raises(VectorSpaceMismatchError):
            store.search(
                db,
                user_id=ub.id,
                source_ids=[sb],
                query_vector=llm.embed(["quantum"], output_dimensionality=128)[0],
                embedding_model="other-emb",
                embedding_dim=128,
                top_k=3,
                min_score=0.0,
            )

        # Delete source invalidates cache and removes results immediately.
        assert store.delete_source(db, user_id=ub.id, source_id=sb) == 1
        db.commit()
        after_del = store.search(
            db,
            user_id=ub.id,
            source_ids=[sb],
            query_vector=q_vec,
            embedding_model="test-emb",
            embedding_dim=64,
            top_k=3,
            min_score=0.0,
        )
        assert after_del == []
    engine.dispose()


def test_default_vector_store_selects_supported_backend(monkeypatch) -> None:
    settings = Settings(_env_file=None, vector_store_backend="faiss")
    store, name = _build_default_vector_store(settings)
    if FAISS_AVAILABLE:
        assert name == "faiss"
        assert isinstance(store, FAISSVectorStore)
    else:
        assert name == "sqlite-numpy"
        assert isinstance(store, SQLiteNumpyVectorStore)

    explicit = Settings(_env_file=None, vector_store_backend="sqlite-numpy")
    store2, name2 = _build_default_vector_store(explicit)
    assert name2 == "sqlite-numpy"
    assert isinstance(store2, SQLiteNumpyVectorStore)
