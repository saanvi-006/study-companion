"""Offline retrieval evaluation harness reporting Hit@1, Hit@3, and MRR.

Run manually from `level2/`:

    .\\.venv\\Scripts\\python.exe tests\\eval_retrieval.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Settings
from llm import FakeLLMClient
from models import Source, User, create_db_engine, create_session_factory, init_db
from rag.chunker import chunk_segments
from rag.extractors import ExtractedSegment
from rag.retriever import retrieve_cited_chunks
from rag.vector_store import SQLiteNumpyVectorStore

CORPUS = [
    (
        "p1",
        "Photosynthesis uses chlorophyll in chloroplasts to capture sunlight and produce sugar.",
    ),
    (
        "p2",
        "Mitochondria synthesize ATP energy molecules via oxidative phosphorylation in cristae.",
    ),
    ("p3", "Mitosis divides a eukaryotic nucleus into two genetically identical daughter cells."),
    ("p4", "Newton's second law states net force equals mass multiplied by acceleration."),
    ("p5", "Ohm's law relates electrical voltage, current, and resistance as V equals I times R."),
    ("p6", "The French Revolution began in 1789 with the storming of the Bastille in Paris."),
]

GOLDEN_QUERIES = [
    ("How do mitochondria generate ATP energy?", "p2"),
    ("Which organelle uses chlorophyll for sunlight?", "p1"),
    ("What law connects voltage current and resistance?", "p5"),
    ("When did the Bastille fall in Paris?", "p6"),
    ("What does mitosis produce after dividing a nucleus?", "p3"),
    ("Formula relating force mass and acceleration", "p4"),
]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            _env_file=None,
            secret_key="eval-secret-key-at-least-32-bytes-long",
            database_url=f"sqlite:///{(Path(tmp_dir) / 'eval.db').as_posix()}",
            rag_min_score=0.05,
        )
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        session_factory = create_session_factory(engine)
        llm = FakeLLMClient()
        store = SQLiteNumpyVectorStore()

        with session_factory() as db:
            user = User(email="eval@example.com", password_hash="x", display_name="Eval")
            db.add(user)
            db.flush()

            source_ids_by_tag: dict[str, str] = {}
            for tag, text in CORPUS:
                src = Source(
                    user_id=user.id,
                    title=tag,
                    raw_text=text,
                    content_hash=tag,
                    char_count=len(text),
                    estimated_tokens=len(text) // 4,
                    strategy="rag",
                )
                db.add(src)
                db.flush()
                chunks = chunk_segments([ExtractedSegment(text=text)])
                vecs = llm.embed([c.content for c in chunks], output_dimensionality=768)
                store.upsert_chunks(
                    db,
                    user_id=user.id,
                    source_id=src.id,
                    chunks=chunks,
                    vectors=vecs,
                    embedding_model=settings.gemini_embed_model,
                    embedding_dim=settings.gemini_embed_dim,
                )
                source_ids_by_tag[tag] = src.id
            db.commit()

            all_ids = list(source_ids_by_tag.values())
            hit1 = 0
            hit3 = 0
            rr_sum = 0.0

            for query, expected_tag in GOLDEN_QUERIES:
                hits = retrieve_cited_chunks(
                    db=db,
                    user_id=user.id,
                    source_ids=all_ids,
                    query=query,
                    settings=settings,
                    llm_client=llm,
                    vector_store=store,
                    top_k=3,
                )
                ranked_tags = [h.chunk.source_title for h in hits]
                rank = ranked_tags.index(expected_tag) + 1 if expected_tag in ranked_tags else 0
                if rank == 1:
                    hit1 += 1
                if 1 <= rank <= 3:
                    hit3 += 1
                    rr_sum += 1.0 / rank
                print(
                    f"Query: {query!r} -> top3={ranked_tags} (expected={expected_tag}, rank={rank})"
                )

            total = len(GOLDEN_QUERIES)
            print(
                f"\nHit@1: {hit1}/{total} ({hit1 / total:.2%}) | "
                f"Hit@3: {hit3}/{total} ({hit3 / total:.2%}) | "
                f"MRR: {rr_sum / total:.3f}"
            )
            passed = hit1 == total and hit3 == total
        engine.dispose()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
