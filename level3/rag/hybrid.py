"""Hybrid retrieval combining dense vectors (FAISS/NumPy) and BM25 via RRF."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.orm import Session

from models import DocumentChunk, Source
from rag.vector_store import RetrievedChunk, VectorStore

_COMPOSITE_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_PART_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BM25_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "what",
        "which",
        "where",
        "when",
        "how",
        "why",
        "does",
        "is",
        "in",
        "of",
        "on",
        "to",
        "by",
        "an",
        "as",
        "at",
        "be",
        "or",
        "it",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving exact codes/identifiers (e.g. RFC-7519, ERR_429)."""
    lowered = text.lower()
    tokens: list[str] = []
    for match in _COMPOSITE_TOKEN_RE.finditer(lowered):
        tok = match.group(0)
        if tok in _BM25_STOPWORDS:
            continue
        tokens.append(tok)
        # Also index sub-parts of hyphen/underscore/dot identifiers so partial matches work.
        if any(sep in tok for sep in ("-", "_", ".")):
            for part in _PART_TOKEN_RE.findall(tok):
                if part and part not in _BM25_STOPWORDS:
                    tokens.append(part)
    return tokens


def bm25_search(
    db: Session,
    *,
    user_id: str,
    source_ids: list[str],
    query: str,
    top_k: int = 10,
) -> list[RetrievedChunk]:
    """Keyword-rank chunks strictly scoped to user_id and source_ids using BM25Okapi."""
    if not source_ids or top_k <= 0 or not query.strip():
        return []

    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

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

    corpus_tokens = [tokenize_for_bm25(chunk.content) for chunk, _title, _fn in rows]
    if not any(corpus_tokens):
        return []

    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    hits: list[RetrievedChunk] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score <= 0.0:
            break
        chunk, source_title, filename = rows[idx]
        hits.append(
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
        if len(hits) >= top_k:
            break
    return hits


def reciprocal_rank_fusion(
    rankings: list[list[RetrievedChunk]],
    *,
    rrf_k: int = 60,
    weights: list[float] | None = None,
    top_k: int = 6,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using Reciprocal Rank Fusion (rank-only, scale-free)."""
    if not rankings or top_k <= 0:
        return []
    if weights is None:
        weights = [1.0] * len(rankings)

    fused_scores: dict[str, float] = {}
    items_by_id: dict[str, RetrievedChunk] = {}

    for ranking, weight in zip(rankings, weights, strict=True):
        if weight <= 0.0:
            continue
        for rank, item in enumerate(ranking, start=1):
            items_by_id.setdefault(item.chunk_id, item)
            fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + (
                weight / (rrf_k + rank)
            )

    ordered_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]
    results: list[RetrievedChunk] = []
    for cid in ordered_ids:
        item = items_by_id[cid]
        results.append(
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
                score=round(fused_scores[cid], 6),
            )
        )
    return results


def hybrid_search(
    db: Session,
    *,
    user_id: str,
    source_ids: list[str],
    query: str,
    query_vector: list[float] | None,
    vector_store: VectorStore,
    embedding_model: str,
    embedding_dim: int,
    top_k: int = 6,
    min_score: float = 0.25,
    mode: str = "hybrid",
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
    candidate_multiplier: int = 3,
) -> list[RetrievedChunk]:
    """Run vector-only, BM25-only, or RRF-fused hybrid retrieval strictly scoped to user."""
    normalized_mode = mode.strip().lower()
    if normalized_mode == "bm25":
        return bm25_search(
            db,
            user_id=user_id,
            source_ids=source_ids,
            query=query,
            top_k=top_k,
        )

    if query_vector is None:
        raise ValueError(f"query_vector is required for retrieval mode '{normalized_mode}'.")

    if normalized_mode == "vector":
        return vector_store.search(
            db,
            user_id=user_id,
            source_ids=source_ids,
            query_vector=query_vector,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            top_k=top_k,
            min_score=min_score,
        )

    candidate_k = max(top_k, top_k * max(1, candidate_multiplier))
    vec_hits = vector_store.search(
        db,
        user_id=user_id,
        source_ids=source_ids,
        query_vector=query_vector,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        top_k=candidate_k,
        min_score=min_score,
    )
    kw_hits = bm25_search(
        db,
        user_id=user_id,
        source_ids=source_ids,
        query=query,
        top_k=candidate_k,
    )
    return reciprocal_rank_fusion(
        [vec_hits, kw_hits],
        rrf_k=rrf_k,
        weights=[vector_weight, bm25_weight],
        top_k=top_k,
    )
