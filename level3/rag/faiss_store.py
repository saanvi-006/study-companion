"""FAISS vector store backed by canonical SQL embeddings (safe on ephemeral disks).

Why DB-backed + in-memory FAISS cache?
- Free-tier hosts (e.g., Render, Hugging Face Spaces) wipe local container files on restart.
- Storing canonical float32 vectors in `document_chunks.embedding_blob` ensures zero data loss.
- Each user gets an isolated `faiss.IndexFlatIP` partition (inner product on L2-normalized
  vectors == exact cosine similarity), rebuilt lazily from the DB whenever missing or invalidated.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from models import DocumentChunk, Source
from rag.chunker import TextChunk
from rag.vector_store import (
    RetrievedChunk,
    VectorSpaceMismatchError,
    VectorStore,
    decode_vector,
    encode_vector,
)

logger = logging.getLogger(__name__)

try:
    import faiss  # type: ignore[import-not-found]

    FAISS_AVAILABLE = True
    FAISS_UNAVAILABLE_REASON: str | None = None
except (ImportError, OSError) as _exc:
    faiss = None  # type: ignore[assignment]
    FAISS_AVAILABLE = False
    FAISS_UNAVAILABLE_REASON = f"{type(_exc).__name__}: {_exc}"


@dataclass
class _UserIndexCache:
    """In-memory exact FAISS index for a single user and vector space."""

    index: faiss.IndexFlatIP
    vectors: np.ndarray  # shape (N, dim), float32, L2-normalized
    metadata: list[RetrievedChunk]  # parallel to index row order (score filled at query time)


class FAISSVectorStore(VectorStore):
    """Per-user FAISS IndexFlatIP store synchronized with SQL DocumentChunk rows."""

    def __init__(self) -> None:
        if not FAISS_AVAILABLE:
            raise RuntimeError(
                f"FAISS native extension could not be loaded ({FAISS_UNAVAILABLE_REASON}). "
                "Use SQLiteNumpyVectorStore on this host or run inside Linux/Docker for FAISS."
            )
        self._lock = threading.RLock()
        # Keyed by (user_id, embedding_model, embedding_dim)
        self._cache: dict[tuple[str, str, int], _UserIndexCache] = {}

    @property
    def cached_partition_count(self) -> int:
        """Number of currently loaded per-user FAISS partitions (useful for tests/metrics)."""
        with self._lock:
            return len(self._cache)

    def invalidate_user(self, user_id: str) -> None:
        """Evict all cached FAISS partitions belonging to one user."""
        with self._lock:
            stale_keys = [key for key in self._cache if key[0] == user_id]
            for key in stale_keys:
                del self._cache[key]

    def invalidate_all(self) -> None:
        """Drop every cached index (simulates a cold container restart)."""
        with self._lock:
            self._cache.clear()

    def _build_user_cache(
        self,
        db: Session,
        *,
        user_id: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> _UserIndexCache:
        stmt = (
            select(DocumentChunk, Source.title, Source.filename)
            .join(Source, Source.id == DocumentChunk.source_id)
            .where(DocumentChunk.user_id == user_id, Source.user_id == user_id)
            .order_by(DocumentChunk.source_id, DocumentChunk.chunk_index)
        )
        rows = db.execute(stmt).all()

        vectors: list[np.ndarray] = []
        metadata: list[RetrievedChunk] = []
        mismatched = 0

        for chunk, source_title, filename in rows:
            if chunk.embedding_model != embedding_model or chunk.embedding_dim != embedding_dim:
                mismatched += 1
                continue
            vec = decode_vector(chunk.embedding_blob, embedding_dim)
            vectors.append(vec)
            metadata.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    source_id=chunk.source_id,
                    source_title=source_title,
                    filename=filename,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    token_estimate=chunk.token_estimate,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    section_heading=chunk.section_heading,
                    score=0.0,
                )
            )

        if not metadata and mismatched > 0:
            raise VectorSpaceMismatchError(
                "Requested sources were indexed with a different embedding model or dimension. "
                "Re-index the source(s) via POST /api/sources/{id}/reindex."
            )

        index = faiss.IndexFlatIP(embedding_dim)
        if vectors:
            matrix = np.ascontiguousarray(np.vstack(vectors), dtype=np.float32)
            index.add(matrix)
        else:
            matrix = np.empty((0, embedding_dim), dtype=np.float32)

        return _UserIndexCache(index=index, vectors=matrix, metadata=metadata)

    def _get_or_build_user_cache(
        self,
        db: Session,
        *,
        user_id: str,
        embedding_model: str,
        embedding_dim: int,
    ) -> _UserIndexCache:
        key = (user_id, embedding_model, embedding_dim)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached

        built = self._build_user_cache(
            db,
            user_id=user_id,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )
        with self._lock:
            self._cache[key] = built
        return built

    def upsert_chunks(
        self,
        db: Session,
        *,
        user_id: str,
        source_id: str,
        chunks: list[TextChunk],
        vectors: list[list[float]],
        embedding_model: str,
        embedding_dim: int,
    ) -> list[DocumentChunk]:
        if len(chunks) != len(vectors):
            raise ValueError("Number of chunks and embedding vectors must match.")

        db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.user_id == user_id,
                DocumentChunk.source_id == source_id,
            )
        )

        rows: list[DocumentChunk] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != embedding_dim:
                raise VectorSpaceMismatchError(
                    f"Embedding vector dim {len(vector)} does not match expected {embedding_dim}."
                )
            row = DocumentChunk(
                user_id=user_id,
                source_id=source_id,
                chunk_index=chunk.index,
                content=chunk.content,
                token_estimate=chunk.token_estimate,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                section_heading=chunk.section_heading,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
                content_hash=chunk.content_hash,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
                embedding_blob=encode_vector(vector),
            )
            db.add(row)
            rows.append(row)

        db.flush()
        self.invalidate_user(user_id)
        return rows

    def search(
        self,
        db: Session,
        *,
        user_id: str,
        source_ids: list[str],
        query_vector: list[float],
        embedding_model: str,
        embedding_dim: int,
        top_k: int = 6,
        min_score: float = 0.25,
    ) -> list[RetrievedChunk]:
        if not source_ids or top_k <= 0:
            return []

        q_arr = np.asarray(query_vector, dtype=np.float32)
        if q_arr.shape[0] != embedding_dim:
            raise VectorSpaceMismatchError(
                f"Query vector dim {q_arr.shape[0]} does not match expected {embedding_dim}."
            )
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return []
        q_matrix = np.ascontiguousarray((q_arr / q_norm).reshape(1, embedding_dim))

        # Check DB directly for source-specific vector-space mismatch when cache misses.
        allowed = set(source_ids)
        partition = self._get_or_build_user_cache(
            db,
            user_id=user_id,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )

        # Ensure source_ids actually have matching rows (vs cloned/stale or newly added rows).
        db_rows = db.execute(
            select(
                DocumentChunk.id, DocumentChunk.embedding_model, DocumentChunk.embedding_dim
            ).where(
                DocumentChunk.user_id == user_id,
                DocumentChunk.source_id.in_(allowed),
            )
        ).all()
        if not db_rows:
            return []

        expected_ids = {
            row_id
            for row_id, model_name, dim in db_rows
            if model_name == embedding_model and dim == embedding_dim
        }
        if not expected_ids:
            raise VectorSpaceMismatchError(
                "Requested sources were indexed with a different embedding model or dimension. "
                "Re-index the source(s) via POST /api/sources/{id}/reindex."
            )

        cached_ids = {item.chunk_id for item in partition.metadata}
        if not expected_ids.issubset(cached_ids):
            # Handles cases like content-hash chunk cloning bypassing upsert_chunks().
            self.invalidate_user(user_id)
            partition = self._get_or_build_user_cache(
                db,
                user_id=user_id,
                embedding_model=embedding_model,
                embedding_dim=embedding_dim,
            )

        matching_positions = [
            idx for idx, item in enumerate(partition.metadata) if item.chunk_id in expected_ids
        ]
        if not matching_positions:
            return []

        # Fast path: query the user's cached FAISS index directly when searching all user chunks.
        if len(matching_positions) == len(partition.metadata):
            k = min(top_k, partition.index.ntotal)
            scores, indices = partition.index.search(q_matrix, k)
            return _collect_hits(partition.metadata, scores[0], indices[0], min_score)

        # Subset path: build an exact scoped IndexFlatIP over only the requested owned sources.
        sub_vectors = np.ascontiguousarray(partition.vectors[matching_positions], dtype=np.float32)
        sub_meta = [partition.metadata[idx] for idx in matching_positions]
        sub_index = faiss.IndexFlatIP(embedding_dim)
        sub_index.add(sub_vectors)
        k = min(top_k, sub_index.ntotal)
        scores, indices = sub_index.search(q_matrix, k)
        return _collect_hits(sub_meta, scores[0], indices[0], min_score)

    def delete_source(self, db: Session, *, user_id: str, source_id: str) -> int:
        res = db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.user_id == user_id,
                DocumentChunk.source_id == source_id,
            )
        )
        self.invalidate_user(user_id)
        return int(res.rowcount or 0)

    def delete_user(self, db: Session, *, user_id: str) -> int:
        res = db.execute(delete(DocumentChunk).where(DocumentChunk.user_id == user_id))
        self.invalidate_user(user_id)
        return int(res.rowcount or 0)


def _collect_hits(
    metadata: list[RetrievedChunk],
    scores: np.ndarray,
    indices: np.ndarray,
    min_score: float,
) -> list[RetrievedChunk]:
    hits: list[RetrievedChunk] = []
    for raw_score, raw_idx in zip(scores, indices, strict=True):
        idx = int(raw_idx)
        score = float(raw_score)
        if idx < 0 or score < min_score:
            continue
        item = metadata[idx]
        hits.append(
            RetrievedChunk(
                chunk_id=item.chunk_id,
                source_id=item.source_id,
                source_title=item.source_title,
                filename=item.filename,
                chunk_index=item.chunk_index,
                content=item.content,
                token_estimate=item.token_estimate,
                page_start=item.page_start,
                page_end=item.page_end,
                section_heading=item.section_heading,
                score=round(score, 4),
            )
        )
    return hits
