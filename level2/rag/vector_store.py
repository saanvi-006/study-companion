"""VectorStore abstraction and SQLite + NumPy cosine similarity implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from models import DocumentChunk, Source
from rag.chunker import TextChunk


class VectorSpaceMismatchError(Exception):
    """Raised when stored chunks use a different embedding model or dimension than queried."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk with similarity score and source citation metadata."""

    chunk_id: str
    source_id: str
    source_title: str
    filename: str | None
    chunk_index: int
    content: str
    token_estimate: int
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    score: float


def encode_vector(values: list[float]) -> bytes:
    """Encode an embedding list into L2-normalized float32 bytes."""
    arr = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tobytes()


def decode_vector(blob: bytes, expected_dim: int) -> np.ndarray:
    """Decode float32 bytes into a 1-D NumPy vector."""
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.shape[0] != expected_dim:
        raise VectorSpaceMismatchError(
            f"Stored vector dim {arr.shape[0]} does not match expected {expected_dim}."
        )
    return arr


class VectorStore(ABC):
    """Swappable vector storage backend (SQLite+NumPy in Level 2, FAISS in Level 3)."""

    @abstractmethod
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
        """Replace all chunks/vectors for a source atomically within the DB session."""

    @abstractmethod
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
        """Return top-K chunks strictly scoped to user_id and source_ids."""

    @abstractmethod
    def delete_source(self, db: Session, *, user_id: str, source_id: str) -> int:
        """Delete all stored chunks for a single owned source."""

    @abstractmethod
    def delete_user(self, db: Session, *, user_id: str) -> int:
        """Delete all stored chunks belonging to a user."""


class SQLiteNumpyVectorStore(VectorStore):
    """Persistent vector store backed by DocumentChunk.embedding_blob and NumPy dot products."""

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

        # Remove any previous index rows for this source before inserting replacements.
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
        q_arr = q_arr / q_norm

        # Filter strictly by user_id and source_ids BEFORE scoring.
        stmt = (
            select(DocumentChunk, Source.title, Source.filename)
            .join(Source, Source.id == DocumentChunk.source_id)
            .where(
                DocumentChunk.user_id == user_id,
                Source.user_id == user_id,
                DocumentChunk.source_id.in_(source_ids),
            )
            .order_by(DocumentChunk.source_id, DocumentChunk.chunk_index)
        )
        rows = db.execute(stmt).all()
        if not rows:
            return []

        vectors: list[np.ndarray] = []
        valid_rows: list[tuple[DocumentChunk, str, str | None]] = []
        mismatched = 0
        for chunk, source_title, filename in rows:
            if chunk.embedding_model != embedding_model or chunk.embedding_dim != embedding_dim:
                mismatched += 1
                continue
            vectors.append(decode_vector(chunk.embedding_blob, embedding_dim))
            valid_rows.append((chunk, source_title, filename))

        if not valid_rows and mismatched > 0:
            raise VectorSpaceMismatchError(
                "Requested sources were indexed with a different embedding model or dimension. "
                "Re-index the source(s) via POST /api/sources/{id}/reindex."
            )
        if not valid_rows:
            return []

        matrix = np.vstack(vectors)
        scores = matrix @ q_arr

        # Sort indices by descending similarity score.
        order = np.argsort(-scores)
        results: list[RetrievedChunk] = []
        for idx in order:
            score = float(scores[int(idx)])
            if score < min_score:
                break
            chunk, source_title, filename = valid_rows[int(idx)]
            results.append(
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
                    score=round(score, 4),
                )
            )
            if len(results) >= top_k:
                break
        return results

    def delete_source(self, db: Session, *, user_id: str, source_id: str) -> int:
        res = db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.user_id == user_id,
                DocumentChunk.source_id == source_id,
            )
        )
        return int(res.rowcount or 0)

    def delete_user(self, db: Session, *, user_id: str) -> int:
        res = db.execute(delete(DocumentChunk).where(DocumentChunk.user_id == user_id))
        return int(res.rowcount or 0)
