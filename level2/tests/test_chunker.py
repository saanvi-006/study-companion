"""Unit tests for structure-aware chunking, overlap, citations, and chunk limits."""

from __future__ import annotations

import pytest

from rag.chunker import ChunkLimitExceededError, chunk_segments, format_citation_location
from rag.extractors import ExtractedSegment


def test_chunk_segments_preserves_page_and_heading_metadata() -> None:
    segments = [
        ExtractedSegment(
            text="Sentence one about biology. " * 25,
            page_number=1,
            section_heading="Overview",
        ),
        ExtractedSegment(
            text="Sentence two about chemistry. " * 25,
            page_number=2,
            section_heading="Reactions",
        ),
    ]
    chunks = chunk_segments(segments, chunk_size_tokens=80, chunk_overlap_tokens=15)
    assert len(chunks) >= 4
    page1_chunks = [c for c in chunks if c.page_start == 1]
    page2_chunks = [c for c in chunks if c.page_start == 2]
    assert page1_chunks and page2_chunks
    assert all(c.page_end == 1 and c.section_heading == "Overview" for c in page1_chunks)
    assert all(c.page_end == 2 and c.section_heading == "Reactions" for c in page2_chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunk_segments_applies_overlap_and_respects_max_chunks() -> None:
    long_text = "\n\n".join(
        f"Paragraph {i}: UniqueMarker{i} explains an important study concept clearly."
        for i in range(12)
    )
    chunks = chunk_segments(
        [ExtractedSegment(text=long_text)],
        chunk_size_tokens=60,
        chunk_overlap_tokens=15,
    )
    assert len(chunks) >= 3
    # Verify adjacent chunks share some trailing content due to overlap.
    assert any(
        token in chunks[1].content for token in chunks[0].content.split()[-6:] if len(token) >= 5
    )

    with pytest.raises(ChunkLimitExceededError):
        chunk_segments(
            [ExtractedSegment(text=long_text)],
            chunk_size_tokens=50,
            chunk_overlap_tokens=10,
            max_chunks=2,
        )


def test_format_citation_location_variants() -> None:
    assert format_citation_location(page_start=3, page_end=3, section_heading="ATP") == "p. 3 · ATP"
    assert format_citation_location(page_start=2, page_end=4) == "pp. 2-4"
    assert format_citation_location(section_heading="Summary") == "Summary"
    assert format_citation_location() == "excerpt"
