"""Comparative retrieval benchmark: Vector vs BM25 vs Hybrid RRF vs Hybrid + Rerank.

Run offline (deterministic bag-of-words vectors) from `level3/`:

    .\\.venv\\Scripts\\python.exe tests\\eval_retrieval.py

Run live with real `gemini-embedding-001` vectors:

    .\\.venv\\Scripts\\python.exe tests\\eval_retrieval.py --live
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings, get_settings
from llm import FakeLLMClient, GeminiClient, LLMClient
from models import Source, User, create_db_engine, create_session_factory, init_db
from rag.chunker import chunk_segments
from rag.extractors import ExtractedSegment
from rag.faiss_store import FAISS_AVAILABLE, FAISSVectorStore
from rag.reranker import LexicalCoverageReranker, NoneReranker, Reranker
from rag.retriever import retrieve_cited_chunks
from rag.vector_store import SQLiteNumpyVectorStore, VectorStore

CORPUS = [
    (
        "bio_photo",
        "Photosynthesis uses chlorophyll in chloroplasts to capture sunlight and produce sugar "
        "via the light-dependent reactions and Calvin cycle.",
    ),
    (
        "bio_mito",
        "Mitochondria synthesize ATP energy molecules via oxidative phosphorylation in cristae "
        "folds along the inner membrane.",
    ),
    (
        "bio_mitosis",
        "Mitosis divides a eukaryotic nucleus into two genetically identical diploid daughter "
        "cells during somatic growth.",
    ),
    (
        "phys_newton",
        "Newton's second law states net force equals mass multiplied by acceleration (F = m * a).",
    ),
    (
        "phys_ohm",
        "Ohm's law relates electrical voltage, current, and resistance as V = I * R in circuits.",
    ),
    (
        "hist_bastille",
        "The French Revolution began in 1789 with the storming of the Bastille fortress in Paris.",
    ),
    (
        "sec_jwt",
        "Standard RFC-7519 defines JSON Web Tokens carrying sub, jti, iat, and exp claims signed "
        "with HS256 using SECRET_KEY.",
    ),
    (
        "api_quota",
        "HTTP error ERR_QUOTA_429 indicates rate limit exhaustion requiring exponential backoff "
        "or model failover.",
    ),
    (
        "rag_faiss",
        "Exact inner-product search in FAISS IndexFlatIP computes cosine similarity when vectors "
        "are L2-normalized beforehand.",
    ),
    (
        "algo_rrf",
        "Reciprocal Rank Fusion (RRF) merges ranked lists using score = weight / (k + rank) "
        "with default smoothing constant k = 60.",
    ),
]

GOLDEN_QUERIES = [
    # Semantic / conceptual queries
    ("How do cells generate chemical energy in organelles?", "bio_mito"),
    ("Which plant organelle absorbs solar light?", "bio_photo"),
    ("How does electrical current relate to resistance?", "phys_ohm"),
    ("Event in Paris marking the start of the revolution", "hist_bastille"),
    ("Process creating two identical daughter nuclei", "bio_mitosis"),
    ("Relation between force, mass, and acceleration", "phys_newton"),
    # Exact-code / acronym / constant queries (where hybrid shines!)
    ("RFC-7519 jti claim", "sec_jwt"),
    ("ERR_QUOTA_429 backoff", "api_quota"),
    ("IndexFlatIP L2-normalized", "rag_faiss"),
    ("smoothing constant k = 60", "algo_rrf"),
    ("SECRET_KEY HS256", "sec_jwt"),
    ("cristae oxidative phosphorylation", "bio_mito"),
]


def _evaluate_mode(
    *,
    db,
    user_id: str,
    source_ids: list[str],
    settings: Settings,
    llm: LLMClient,
    store: VectorStore,
    mode: str,
    min_score: float,
    reranker: Reranker | None = None,
) -> tuple[int, int, float]:
    hit1 = 0
    hit3 = 0
    rr_sum = 0.0
    for query, expected in GOLDEN_QUERIES:
        hits = retrieve_cited_chunks(
            db=db,
            user_id=user_id,
            source_ids=source_ids,
            query=query,
            settings=settings,
            llm_client=llm,
            vector_store=store,
            top_k=3,
            min_score=min_score,
            mode=mode,
            reranker=reranker,
        )
        ranked = [h.chunk.source_title for h in hits]
        rank = ranked.index(expected) + 1 if expected in ranked else 0
        if rank == 1:
            hit1 += 1
        if 1 <= rank <= 3:
            hit3 += 1
            rr_sum += 1.0 / rank
    return hit1, hit3, rr_sum / len(GOLDEN_QUERIES)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare Vector vs BM25 vs Hybrid RRF vs Hybrid + Lexical Rerank."
    )
    parser.add_argument("--live", action="store_true", help="Use real gemini-embedding-001.")
    args = parser.parse_args()

    if args.live:
        live_settings = get_settings()
        if not live_settings.gemini_api_key.strip():
            print("SKIP: GEMINI_API_KEY is empty; cannot run --live eval.")
            return 1
        llm: LLMClient = GeminiClient(live_settings)
        embed_model = live_settings.gemini_embed_model
        embed_dim = live_settings.gemini_embed_dim
        min_score = 0.25
        label = f"LIVE ({embed_model}, dim={embed_dim})"
    else:
        llm = FakeLLMClient()
        embed_model = "gemini-embedding-001"
        embed_dim = 768
        min_score = 0.05
        label = "OFFLINE (FakeLLMClient bag-of-words, dim=768)"

    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            _env_file=None,
            secret_key="eval-secret-key-at-least-32-bytes-long",
            database_url=f"sqlite:///{(Path(tmp_dir) / 'eval_l3.db').as_posix()}",
            gemini_embed_model=embed_model,
            gemini_embed_dim=embed_dim,
            rag_min_score=min_score,
        )
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        session_factory = create_session_factory(engine)
        store = FAISSVectorStore() if FAISS_AVAILABLE else SQLiteNumpyVectorStore()
        backend_name = "faiss" if FAISS_AVAILABLE else "sqlite-numpy (FAISS blocked by host policy)"

        with session_factory() as db:
            user = User(email="eval@example.com", password_hash="x", display_name="Eval")
            db.add(user)
            db.flush()

            texts = [text for _tag, text in CORPUS]
            vectors = llm.embed(
                texts,
                model=embed_model,
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=embed_dim,
            )
            source_ids: list[str] = []
            for (tag, text), vec in zip(CORPUS, vectors, strict=True):
                src = Source(
                    user_id=user.id,
                    title=tag,
                    raw_text=text,
                    content_hash=tag,
                    char_count=len(text),
                    estimated_tokens=len(text) // 4,
                    strategy="rag",
                    embedding_model=embed_model,
                    embedding_dim=embed_dim,
                )
                db.add(src)
                db.flush()
                chunks = chunk_segments([ExtractedSegment(text=text)])
                store.upsert_chunks(
                    db,
                    user_id=user.id,
                    source_id=src.id,
                    chunks=chunks,
                    vectors=[vec],
                    embedding_model=embed_model,
                    embedding_dim=embed_dim,
                )
                source_ids.append(src.id)
            db.commit()

            total = len(GOLDEN_QUERIES)
            print(f"=== Retrieval Comparison — {label} | backend={backend_name} ({total} q) ===")
            print(f"{'Mode':<18} {'Hit@1':<16} {'Hit@3':<16} {'MRR':<8}")
            print("-" * 60)
            rerank_hit3 = 0
            runs: list[tuple[str, str, Reranker | None]] = [
                ("vector", "vector", NoneReranker()),
                ("bm25", "bm25", NoneReranker()),
                ("hybrid", "hybrid", NoneReranker()),
                ("hybrid+rerank", "hybrid", LexicalCoverageReranker()),
            ]
            for label_name, mode, reranker in runs:
                hit1, hit3, mrr = _evaluate_mode(
                    db=db,
                    user_id=user.id,
                    source_ids=source_ids,
                    settings=settings,
                    llm=llm,
                    store=store,
                    mode=mode,
                    min_score=min_score,
                    reranker=reranker,
                )
                print(
                    f"{label_name:<18} {hit1}/{total} ({hit1 / total:>6.1%})   "
                    f"{hit3}/{total} ({hit3 / total:>6.1%})   {mrr:.3f}"
                )
                if label_name == "hybrid+rerank":
                    rerank_hit3 = hit3
        engine.dispose()
    return 0 if rerank_hit3 == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
