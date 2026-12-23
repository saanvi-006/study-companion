"""Structure-aware text chunker preserving PDF pages and Markdown/DOCX headings."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from rag.extractors import ExtractedSegment

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkLimitExceededError(Exception):
    """Raised when a document produces more chunks than the configured limit."""


@dataclass(frozen=True)
class TextChunk:
    """Single retrievable chunk with citation metadata and character offsets."""

    index: int
    content: str
    token_estimate: int
    page_start: int | None
    page_end: int | None
    section_heading: str | None
    char_start: int
    char_end: int
    content_hash: str


def estimate_tokens(text: str) -> int:
    """Estimate token count using ~4 characters per token."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def format_citation_location(
    *,
    page_start: int | None = None,
    page_end: int | None = None,
    section_heading: str | None = None,
) -> str:
    """Render a compact human-readable citation location string."""
    parts: list[str] = []
    if page_start is not None:
        if page_end is not None and page_end != page_start:
            parts.append(f"pp. {page_start}-{page_end}")
        else:
            parts.append(f"p. {page_start}")
    if section_heading:
        parts.append(section_heading[:80])
    return " · ".join(parts) if parts else "excerpt"


def _split_oversized_unit(unit: str, max_chars: int) -> list[str]:
    if len(unit) <= max_chars:
        return [unit]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit) if s.strip()]
    if len(sentences) > 1:
        pieces: list[str] = []
        current = ""
        for sentence in sentences:
            if len(sentence) > max_chars:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.extend(_hard_slice_words(sentence, max_chars))
                continue
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= max_chars:
                current = candidate
            else:
                pieces.append(current)
                current = sentence
        if current:
            pieces.append(current)
        return pieces

    return _hard_slice_words(unit, max_chars)


def _hard_slice_words(text: str, max_chars: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            for start in range(0, len(word), max_chars):
                pieces.append(word[start : start + max_chars])
            continue
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _tail_overlap(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    snippet = text[-overlap_chars:]
    space_idx = snippet.find(" ")
    if space_idx != -1 and space_idx < len(snippet) - 1:
        return snippet[space_idx + 1 :].strip()
    return snippet.strip()


def _chunk_single_segment(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        units.extend(_split_oversized_unit(para, max_chars))

    if not units:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in units:
        added_len = len(unit) + (2 if current_parts else 0)
        if current_len + added_len > max_chars and current_parts:
            chunk_text = "\n\n".join(current_parts).strip()
            if chunk_text:
                chunks.append(chunk_text)
            overlap_text = _tail_overlap(chunk_text, overlap_chars)
            if overlap_text and len(overlap_text) + 2 + len(unit) <= max_chars:
                current_parts = [overlap_text, unit]
                current_len = len(overlap_text) + 2 + len(unit)
            else:
                current_parts = [unit]
                current_len = len(unit)
        else:
            current_parts.append(unit)
            current_len += added_len

    if current_parts:
        final_chunk = "\n\n".join(current_parts).strip()
        if final_chunk:
            chunks.append(final_chunk)
    return chunks


def chunk_segments(
    segments: list[ExtractedSegment],
    *,
    chunk_size_tokens: int = 450,
    chunk_overlap_tokens: int = 80,
    max_chunks: int = 500,
) -> list[TextChunk]:
    """Split extracted segments into overlapping chunks while preserving page/heading metadata."""
    max_chars = max(200, chunk_size_tokens * 4)
    overlap_chars = min(max_chars // 3, max(0, chunk_overlap_tokens * 4))

    results: list[TextChunk] = []
    cursor = 0

    for seg in segments:
        seg_text = seg.text.strip()
        if not seg_text:
            continue

        raw_chunks = _chunk_single_segment(seg_text, max_chars, overlap_chars)
        search_from = 0
        for content in raw_chunks:
            local_start = seg_text.find(content, search_from)
            if local_start == -1:
                local_start = max(0, min(search_from, len(seg_text)))
            char_start = cursor + local_start
            char_end = char_start + len(content)
            # Advance softly to account for overlap across consecutive chunks.
            search_from = max(search_from, local_start + max(1, len(content) - overlap_chars))

            results.append(
                TextChunk(
                    index=len(results),
                    content=content,
                    token_estimate=estimate_tokens(content),
                    page_start=seg.page_number,
                    page_end=seg.page_number,
                    section_heading=seg.section_heading,
                    char_start=char_start,
                    char_end=char_end,
                    content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                )
            )
            if len(results) > max_chunks:
                raise ChunkLimitExceededError(
                    f"Document exceeds the maximum of {max_chunks} chunks. "
                    "Please split the document into smaller parts."
                )

        cursor += len(seg_text) + 2

    return results
