"""Unit tests for heuristic and LLM-judge groundedness/hallucination checking."""

from __future__ import annotations

from config import Settings
from llm import FakeLLMClient, LLMOverloadedError
from rag.groundedness import check_groundedness, heuristic_groundedness_check
from rag.retriever import CitedChunk
from rag.vector_store import RetrievedChunk


def _cited(content: str) -> list[CitedChunk]:
    return [
        CitedChunk(
            label="C1",
            location="p. 1",
            chunk=RetrievedChunk(
                chunk_id="ch-1",
                source_id="src-1",
                source_title="Bio",
                filename="bio.pdf",
                chunk_index=0,
                content=content,
                token_estimate=20,
                page_start=1,
                page_end=1,
                section_heading="ATP",
                score=0.8,
            ),
        )
    ]


def test_heuristic_accepts_grounded_answer_and_ignores_questions() -> None:
    chunks = _cited(
        "Mitochondria synthesize ATP via oxidative phosphorylation across 32 steps in cristae."
    )
    answer = (
        "Mitochondria produce ATP using oxidative phosphorylation across 32 steps "
        "in cristae [C1]. Does that match what you expected?"
    )
    report = heuristic_groundedness_check(answer, chunks, threshold=0.65)
    assert report.supported is True
    assert report.score == 1.0
    assert report.unsupported_claims == []


def test_heuristic_catches_hallucinated_number_and_low_overlap() -> None:
    chunks = _cited("Mitochondria synthesize ATP via oxidative phosphorylation in cristae.")
    bad_num = "Mitochondria produce 980 ATP molecules per millisecond [C1]."
    r1 = heuristic_groundedness_check(bad_num, chunks, threshold=0.65)
    assert r1.supported is False
    assert any("980" in claim for claim in r1.unsupported_claims)

    unrelated = (
        "Quantum entanglement teleports spacecraft through wormholes across distant galaxies [C1]."
    )
    r2 = heuristic_groundedness_check(unrelated, chunks, threshold=0.65)
    assert r2.supported is False
    assert r2.unsupported_claims


def test_heuristic_handles_empty_chunks_abstention_vs_hallucination() -> None:
    abstain = heuristic_groundedness_check(
        "The uploaded study materials do not contain information about black holes.",
        [],
    )
    assert abstain.supported is True
    assert abstain.score == 1.0

    made_up = heuristic_groundedness_check(
        "Black holes evaporate slowly through Hawking radiation over billions of years.",
        [],
    )
    assert made_up.supported is False
    assert made_up.score == 0.0


def test_check_groundedness_llm_judge_and_fallback_and_none() -> None:
    chunks = _cited("Enzymes lower activation energy without being consumed.")

    settings_none = Settings(_env_file=None, groundedness_mode="none")
    r_none = check_groundedness(
        answer="Anything goes 999.",
        cited_chunks=chunks,
        settings=settings_none,
        llm_client=FakeLLMClient(),
    )
    assert r_none.method == "none" and r_none.supported is True

    def judge_factory(_schema, _sys, _usr):
        return {
            "score": 0.4,
            "supported": False,
            "unsupported_claims": ["Claimed enzymes raise temperature."],
        }

    settings_llm = Settings(_env_file=None, groundedness_mode="llm", groundedness_threshold=0.65)
    r_llm = check_groundedness(
        answer="Enzymes raise temperature.",
        cited_chunks=chunks,
        settings=settings_llm,
        llm_client=FakeLLMClient(structured_factory=judge_factory),
    )
    assert r_llm.method == "llm"
    assert r_llm.supported is False
    assert r_llm.unsupported_claims == ["Claimed enzymes raise temperature."]

    # Falls back to heuristic when LLM judge is overloaded.
    r_fb = check_groundedness(
        answer="Enzymes lower activation energy without being consumed [C1].",
        cited_chunks=chunks,
        settings=settings_llm,
        llm_client=FakeLLMClient(fail_with=LLMOverloadedError("All models are overloaded")),
    )
    assert r_fb.method == "heuristic"
    assert r_fb.supported is True
