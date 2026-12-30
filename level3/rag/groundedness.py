"""Groundedness and hallucination checking for RAG answers.

Two layers are supported:
- `heuristic` (default, zero extra API calls): catches unsupported numeric claims and
  low-overlap declarative sentences relative to the retrieved chunks.
- `llm` (optional LLM-as-a-Judge): calls `prompts/groundedness.md` with structured JSON
  output, falling back gracefully to `heuristic` on API errors.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from config import Settings
from llm import LLMClient, LLMError, load_prompt, wrap_untrusted_text
from rag.retriever import CitedChunk
from schemas import GroundednessJudgePayload

logger = logging.getLogger(__name__)

_CITATION_BRACKET_RE = re.compile(r"\[C\d+(?:\s*,\s*C\d+)*\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)]|#{1,6})\s+")
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])\d+(?:,\d{3})*(?:\.\d+)?%?")
_TOKEN_RE = re.compile(r"[a-z]{4,}")

_FILLER_WORDS = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "have",
        "been",
        "were",
        "what",
        "which",
        "where",
        "when",
        "your",
        "their",
        "there",
        "these",
        "those",
        "about",
        "would",
        "could",
        "should",
        "because",
        "while",
        "into",
        "also",
        "more",
        "most",
        "some",
        "only",
        "than",
        "then",
        "them",
        "they",
        "here",
        "below",
        "above",
        "based",
        "notes",
        "study",
        "material",
        "materials",
        "passage",
        "passages",
        "uploaded",
        "document",
        "documents",
        "according",
        "provided",
        "summary",
        "answer",
        "question",
        "clear",
        "clearly",
        "simple",
        "helps",
        "helpful",
        "remember",
        "example",
        "comparison",
        "however",
        "overall",
        "explain",
        "explains",
        "right",
        "great",
        "good",
        "pieces",
        "picture",
    }
)

_ABSTENTION_MARKERS = (
    "do not contain",
    "don't contain",
    "does not contain",
    "doesn't contain",
    "not covered",
    "not mentioned",
    "no matching",
    "cannot find",
    "can't find",
    "not in the uploaded",
    "not provided in",
    "outside the provided",
)


@dataclass(frozen=True)
class GroundednessReport:
    """Result of evaluating whether an answer is supported by retrieved context."""

    score: float
    supported: bool
    unsupported_claims: list[str]
    method: str

    def to_dict(self) -> dict:
        return {
            "score": round(max(0.0, min(1.0, self.score)), 3),
            "supported": self.supported,
            "unsupported_claims": self.unsupported_claims[:10],
            "method": self.method,
        }


def _extract_numbers(text: str) -> set[str]:
    cleaned = _CITATION_BRACKET_RE.sub("", text)
    nums: set[str] = set()
    for match in _NUMBER_RE.finditer(cleaned):
        nums.add(match.group(0).replace(",", ""))
    return nums


def _meaningful_tokens(text: str) -> list[str]:
    cleaned = _CITATION_BRACKET_RE.sub("", text).lower()
    return [tok for tok in _TOKEN_RE.findall(cleaned) if tok not in _FILLER_WORDS]


def _token_supported(token: str, source_tokens: set[str], source_stems: set[str]) -> bool:
    if token in source_tokens:
        return True
    if len(token) >= 5 and token[:5] in source_stems:
        return True
    return False


def _is_abstention(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def heuristic_groundedness_check(
    answer: str,
    cited_chunks: list[CitedChunk],
    *,
    threshold: float = 0.65,
) -> GroundednessReport:
    """Fast deterministic check catching ungrounded numbers and low-overlap claims."""
    cleaned_answer = (answer or "").strip()
    if not cleaned_answer:
        return GroundednessReport(score=1.0, supported=True, unsupported_claims=[], method="none")

    if not cited_chunks:
        if _is_abstention(cleaned_answer):
            return GroundednessReport(
                score=1.0,
                supported=True,
                unsupported_claims=[],
                method="heuristic",
            )
        return GroundednessReport(
            score=0.0,
            supported=False,
            unsupported_claims=["Answer made factual claims without any matching source chunks."],
            method="heuristic",
        )

    source_blob = " ".join(
        f"{item.chunk.section_heading or ''} {item.chunk.content}" for item in cited_chunks
    )
    source_tokens = set(_meaningful_tokens(source_blob))
    source_stems = {tok[:5] for tok in source_tokens if len(tok) >= 5}
    source_numbers = _extract_numbers(source_blob)

    raw_sentences = _SENTENCE_SPLIT_RE.split(cleaned_answer)
    checked = 0
    unsupported: list[str] = []

    for raw in raw_sentences:
        sent = _LIST_PREFIX_RE.sub("", raw).strip()
        if not sent or sent.endswith("?") or sent.startswith("|") or len(sent) < 20:
            continue
        if _is_abstention(sent):
            continue

        sent_numbers = _extract_numbers(sent)
        missing_numbers = sorted(n for n in sent_numbers if n not in source_numbers)
        tokens = _meaningful_tokens(sent)

        if not tokens and not missing_numbers:
            continue

        checked += 1
        if missing_numbers:
            snippet = sent[:140] + ("..." if len(sent) > 140 else "")
            unsupported.append(
                f"Number(s) {', '.join(missing_numbers)} not found in retrieved notes: {snippet}"
            )
            continue

        if len(tokens) >= 4:
            overlap = sum(
                1 for tok in tokens if _token_supported(tok, source_tokens, source_stems)
            ) / len(tokens)
            if overlap < 0.30:
                snippet = sent[:140] + ("..." if len(sent) > 140 else "")
                unsupported.append(f"Low source overlap ({overlap:.0%}): {snippet}")

    if checked == 0:
        return GroundednessReport(
            score=1.0,
            supported=True,
            unsupported_claims=[],
            method="heuristic",
        )

    score = max(0.0, 1.0 - (len(unsupported) / checked))
    has_missing_num = any(claim.startswith("Number(s)") for claim in unsupported)
    supported = (score >= threshold) and not has_missing_num
    return GroundednessReport(
        score=round(score, 3),
        supported=supported,
        unsupported_claims=unsupported,
        method="heuristic",
    )


def check_groundedness(
    *,
    answer: str,
    cited_chunks: list[CitedChunk],
    settings: Settings,
    llm_client: LLMClient,
    source_block: str | None = None,
) -> GroundednessReport:
    """Evaluate answer groundedness using the configured mode (`heuristic`, `llm`, or `none`)."""
    mode = settings.groundedness_mode.strip().lower()
    if mode == "none":
        return GroundednessReport(score=1.0, supported=True, unsupported_claims=[], method="none")

    if mode != "llm":
        return heuristic_groundedness_check(
            answer,
            cited_chunks,
            threshold=settings.groundedness_threshold,
        )

    if not cited_chunks:
        return heuristic_groundedness_check(
            answer,
            cited_chunks,
            threshold=settings.groundedness_threshold,
        )

    chunks_text = source_block or "\n\n".join(item.chunk.content for item in cited_chunks)
    user_prompt = "\n\n".join(
        [
            wrap_untrusted_text("study_material", chunks_text),
            wrap_untrusted_text("draft_answer", answer),
        ]
    )
    try:
        judged = llm_client.generate_structured(
            system_prompt=load_prompt("groundedness.md"),
            user_prompt=user_prompt,
            schema=GroundednessJudgePayload,
            model=settings.gemini_model_fast,
            max_output_tokens=512,
            temperature=0.0,
        )
        score = max(0.0, min(1.0, float(judged.score)))
        return GroundednessReport(
            score=round(score, 3),
            supported=bool(judged.supported and score >= settings.groundedness_threshold),
            unsupported_claims=list(judged.unsupported_claims),
            method="llm",
        )
    except LLMError as exc:
        logger.warning("LLM groundedness check failed (%s); falling back to heuristic.", exc)
        return heuristic_groundedness_check(
            answer,
            cited_chunks,
            threshold=settings.groundedness_threshold,
        )
