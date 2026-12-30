"""Unit tests for LexicalCoverageReranker, LLMReranker, and NoneReranker."""

from __future__ import annotations

from config import Settings
from llm import FakeLLMClient, LLMOverloadedError
from rag.reranker import LexicalCoverageReranker, LLMReranker, NoneReranker, build_reranker
from rag.vector_store import RetrievedChunk


def _item(cid: str, content: str, *, heading: str | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        source_id="src-1",
        source_title="Notes",
        filename="notes.pdf",
        chunk_index=0,
        content=content,
        token_estimate=15,
        page_start=1,
        page_end=1,
        section_heading=heading,
        score=0.5,
    )


def test_lexical_coverage_reranker_promotes_full_coverage_and_phrase() -> None:
    c_spam = _item("spam", "Mitochondria mitochondria mitochondria membranes organelles.")
    c_partial = _item("partial", "Mitochondria produce ATP inside eukaryotic cells.")
    c_exact = _item(
        "exact",
        "Mitochondria produce ATP via oxidative phosphorylation in inner cristae.",
    )
    reranker = LexicalCoverageReranker()
    ranked = reranker.rerank(
        "How do mitochondria produce ATP via oxidative phosphorylation?",
        [c_spam, c_partial, c_exact],
        top_k=3,
    )
    assert [r.chunk_id for r in ranked] == ["exact", "partial", "spam"]
    assert ranked[0].score > ranked[1].score > ranked[2].score


def test_llm_reranker_validates_indices_and_falls_back_on_error() -> None:
    c1 = _item("c1", "Photosynthesis uses chlorophyll in chloroplasts.")
    c2 = _item("c2", "Mitosis divides somatic cell nuclei.")
    c3 = _item("c3", "Calvin cycle fixes CO2 into glucose using ATP and NADPH.")

    def reorder_factory(_schema, _sys, _usr):
        # Includes an out-of-range ID (99) and duplicate (3) that must be ignored.
        return {"ranked_indices": [3, 99, 3, 1]}

    settings = Settings(_env_file=None, reranker_mode="llm")
    llm = FakeLLMClient(structured_factory=reorder_factory)
    reranker = LLMReranker(settings, llm)
    ranked = reranker.rerank("How does the Calvin cycle fix glucose?", [c1, c2, c3], top_k=3)
    assert [r.chunk_id for r in ranked] == ["c3", "c1", "c2"]

    # On LLM outage, falls back smoothly to LexicalCoverageReranker without crashing.
    failing_llm = FakeLLMClient(fail_with=LLMOverloadedError("All models are overloaded"))
    fallback_ranked = LLMReranker(settings, failing_llm).rerank(
        "Calvin cycle glucose CO2", [c1, c2, c3], top_k=2
    )
    assert len(fallback_ranked) == 2
    assert fallback_ranked[0].chunk_id == "c3"


def test_none_reranker_and_factory_selection() -> None:
    c1 = _item("c1", "First chunk")
    c2 = _item("c2", "Second chunk")
    assert [r.chunk_id for r in NoneReranker().rerank("q", [c1, c2], top_k=1)] == ["c1"]

    assert isinstance(build_reranker(Settings(_env_file=None, reranker_mode="none")), NoneReranker)
    assert isinstance(
        build_reranker(Settings(_env_file=None, reranker_mode="lexical")),
        LexicalCoverageReranker,
    )
    assert isinstance(
        build_reranker(Settings(_env_file=None, reranker_mode="llm"), FakeLLMClient()),
        LLMReranker,
    )
