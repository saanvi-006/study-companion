"""RAG retrieval, prompt chunk formatting, sampling, and server-side citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from config import Settings
from llm import LLMClient, wrap_untrusted_text
from models import DocumentChunk, Source
from rag.chunker import format_citation_location
from rag.hybrid import hybrid_search
from rag.reranker import NoneReranker, Reranker
from rag.vector_store import RetrievedChunk, VectorStore

_CITATION_GROUP_RE = re.compile(r"\[(C\d+(?:\s*,\s*C\d+)*)\]")
_CITATION_ID_RE = re.compile(r"C(\d+)")


@dataclass(frozen=True)
class CitedChunk:
    """Retrieved chunk paired with its turn-local citation marker (e.g. C1)."""

    label: str
    chunk: RetrievedChunk
    location: str

    def to_citation_dict(self) -> dict:
        excerpt = self.chunk.content.strip().replace("\n", " ")
        if len(excerpt) > 220:
            excerpt = excerpt[:217].rstrip() + "..."
        return {
            "label": self.label,
            "chunk_id": self.chunk.chunk_id,
            "source_id": self.chunk.source_id,
            "source_title": self.chunk.source_title,
            "filename": self.chunk.filename,
            "page_start": self.chunk.page_start,
            "page_end": self.chunk.page_end,
            "section_heading": self.chunk.section_heading,
            "location": self.location,
            "excerpt": excerpt,
            "score": self.chunk.score,
        }


def assign_citation_labels(chunks: list[RetrievedChunk]) -> list[CitedChunk]:
    """Assign sequential citation labels (C1, C2, ...) to retrieved chunks."""
    items: list[CitedChunk] = []
    for idx, chunk in enumerate(chunks, start=1):
        location = format_citation_location(
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            section_heading=chunk.section_heading,
        )
        items.append(CitedChunk(label=f"C{idx}", chunk=chunk, location=location))
    return items


def apply_token_budget(chunks: list[RetrievedChunk], max_tokens: int) -> list[RetrievedChunk]:
    """Keep top chunks within the context token budget (always retaining the top match)."""
    if not chunks:
        return []
    selected: list[RetrievedChunk] = []
    used = 0
    for chunk in chunks:
        if selected and used + chunk.token_estimate > max_tokens:
            continue
        selected.append(chunk)
        used += chunk.token_estimate
    return selected


def retrieve_cited_chunks(
    *,
    db: Session,
    user_id: str,
    source_ids: list[str],
    query: str,
    settings: Settings,
    llm_client: LLMClient,
    vector_store: VectorStore,
    top_k: int | None = None,
    min_score: float | None = None,
    max_tokens: int | None = None,
    mode: str | None = None,
    reranker: Reranker | None = None,
) -> list[CitedChunk]:
    """Run vector/BM25/hybrid retrieval, optional reranking, token budgeting, and labeling."""
    if not source_ids or not query.strip():
        return []

    final_k = top_k if top_k is not None else settings.rag_top_k
    use_rerank = reranker is not None and not isinstance(reranker, NoneReranker)
    fetch_k = (
        max(final_k, final_k * max(1, settings.rerank_candidate_multiplier))
        if use_rerank
        else final_k
    )

    retrieval_mode = (mode or settings.retrieval_mode).strip().lower()
    query_vec: list[float] | None = None
    if retrieval_mode != "bm25":
        query_vec = llm_client.embed(
            [query],
            model=settings.gemini_embed_model,
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=settings.gemini_embed_dim,
        )[0]

    raw_hits = hybrid_search(
        db,
        user_id=user_id,
        source_ids=source_ids,
        query=query,
        query_vector=query_vec,
        vector_store=vector_store,
        embedding_model=settings.gemini_embed_model,
        embedding_dim=settings.gemini_embed_dim,
        top_k=fetch_k,
        min_score=min_score if min_score is not None else settings.rag_min_score,
        mode=retrieval_mode,
        rrf_k=settings.rrf_k,
        vector_weight=settings.hybrid_vector_weight,
        bm25_weight=settings.hybrid_bm25_weight,
        candidate_multiplier=settings.hybrid_candidate_multiplier,
    )
    ranked_hits = (
        reranker.rerank(query, raw_hits, top_k=final_k)
        if use_rerank and reranker is not None
        else raw_hits[:final_k]
    )
    budgeted = apply_token_budget(
        ranked_hits,
        max_tokens if max_tokens is not None else settings.rag_context_max_tokens,
    )
    return assign_citation_labels(budgeted)


def sample_source_chunks(
    *,
    db: Session,
    user_id: str,
    source: Source,
    max_tokens: int,
    max_chunks: int = 8,
) -> list[CitedChunk]:
    """Evenly sample chunks across a document for full-coverage quizzes and flashcards."""
    rows = list(
        db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.user_id == user_id, DocumentChunk.source_id == source.id)
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )
    if not rows:
        return []

    if len(rows) <= max_chunks:
        picked = rows
    else:
        step = (len(rows) - 1) / max(1, max_chunks - 1)
        indices = sorted({round(i * step) for i in range(max_chunks)})
        picked = [rows[idx] for idx in indices]

    retrieved = [
        RetrievedChunk(
            chunk_id=row.id,
            source_id=source.id,
            source_title=source.title,
            filename=source.filename,
            chunk_index=row.chunk_index,
            content=row.content,
            token_estimate=row.token_estimate,
            page_start=row.page_start,
            page_end=row.page_end,
            section_heading=row.section_heading,
            score=1.0,
        )
        for row in picked
    ]
    budgeted = apply_token_budget(retrieved, max_tokens)
    return assign_citation_labels(budgeted)


def select_chunks_for_study_tool(
    *,
    db: Session,
    user_id: str,
    source: Source,
    topic: str,
    settings: Settings,
    llm_client: LLMClient,
    vector_store: VectorStore,
) -> list[CitedChunk]:
    """Retrieve topic-relevant chunks when focused, or evenly sample across the whole document."""
    clean_topic = topic.strip()
    if clean_topic:
        hits = retrieve_cited_chunks(
            db=db,
            user_id=user_id,
            source_ids=[source.id],
            query=clean_topic,
            settings=settings,
            llm_client=llm_client,
            vector_store=vector_store,
            top_k=max(settings.rag_top_k, 8),
            min_score=0.05,
        )
        if hits:
            return hits
    return sample_source_chunks(
        db=db,
        user_id=user_id,
        source=source,
        max_tokens=settings.rag_context_max_tokens,
    )


def format_chunks_for_prompt(cited_chunks: list[CitedChunk]) -> str:
    """Format retrieved chunks inside escaped untrusted delimiters with citation markers."""
    if not cited_chunks:
        return "NO MATCHING CHUNKS FOUND."
    blocks: list[str] = []
    for item in cited_chunks:
        source_label = (item.chunk.filename or item.chunk.source_title).replace('"', "'")
        location_label = item.location.replace('"', "'")
        safe_content = wrap_untrusted_text("study_chunk", item.chunk.content)
        inner = safe_content.removeprefix("<study_chunk>\n").removesuffix("\n</study_chunk>")
        blocks.append(
            f'<study_chunk id="{item.label}" source="{source_label}" '
            f'location="{location_label}">\n{inner}\n</study_chunk>'
        )
    return "\n\n".join(blocks)


def extract_verified_citations(reply_text: str, cited_chunks: list[CitedChunk]) -> list[dict]:
    """Verify [C#] markers in assistant text against retrieved chunks; drop hallucinated IDs."""
    if not reply_text or not cited_chunks:
        return []
    by_label = {item.label: item for item in cited_chunks}
    seen: dict[str, dict] = {}
    for group in _CITATION_GROUP_RE.finditer(reply_text):
        for id_match in _CITATION_ID_RE.finditer(group.group(1)):
            label = f"C{id_match.group(1)}"
            if label in by_label and label not in seen:
                seen[label] = by_label[label].to_citation_dict()
    return list(seen.values())
