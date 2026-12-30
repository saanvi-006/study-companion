"""Second-stage rerankers comparing (query, chunk) jointly after hybrid retrieval."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

from config import Settings
from llm import LLMClient, LLMError, load_prompt, wrap_untrusted_text
from rag.vector_store import RetrievedChunk
from schemas import RerankPayload

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_STOPWORDS = frozenset(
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
        "do",
    }
)


def _content_tokens(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


class Reranker(ABC):
    """Interface for second-stage passage rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return up to top_k candidates reordered best-first."""


class NoneReranker(Reranker):
    """Pass-through reranker preserving first-stage retrieval order (useful for ablations)."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        return candidates[: max(0, top_k)]


class LexicalCoverageReranker(Reranker):
    """Fast, zero-API reranker scoring joint (query, chunk) term coverage and phrase proximity.

    Unlike single-term frequency (which can reward repeating one keyword many times), coverage
    rewards passages that address *all* distinct meaningful terms from the query, plus exact
    contiguous phrases/bigrams, anchored by the first-stage retrieval rank.
    """

    def __init__(
        self,
        *,
        coverage_weight: float = 0.50,
        phrase_weight: float = 0.25,
        prior_rank_weight: float = 0.25,
    ) -> None:
        self.coverage_weight = coverage_weight
        self.phrase_weight = phrase_weight
        self.prior_rank_weight = prior_rank_weight

    def _score_pair(
        self,
        query_lower: str,
        query_tokens: list[str],
        query_bigrams: list[str],
        candidate: RetrievedChunk,
        prior_rank: int,
    ) -> float:
        haystack_raw = f"{candidate.section_heading or ''} {candidate.content}".lower()
        haystack_tokens = set(_content_tokens(haystack_raw))

        if query_tokens:
            unique_q = set(query_tokens)
            matched = sum(
                1
                for tok in unique_q
                if tok in haystack_tokens or (len(tok) >= 4 and tok in haystack_raw)
            )
            coverage = matched / len(unique_q)
        else:
            coverage = 0.0

        # Reward exact query phrase, else fraction of matched adjacent bigrams.
        if len(query_tokens) >= 2 and query_lower in haystack_raw:
            phrase_score = 1.0
        elif query_bigrams:
            matched_bg = sum(1 for bg in query_bigrams if bg in haystack_raw)
            phrase_score = matched_bg / len(query_bigrams)
        else:
            phrase_score = 0.0

        prior_score = 1.0 / (1.0 + prior_rank)
        return (
            self.coverage_weight * coverage
            + self.phrase_weight * phrase_score
            + self.prior_rank_weight * prior_score
        )

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates or top_k <= 0:
            return []

        query_lower = " ".join(_TOKEN_RE.findall(query.lower()))
        query_tokens = _content_tokens(query)
        query_bigrams = [
            f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)
        ]

        scored: list[tuple[float, int, RetrievedChunk]] = []
        for idx, candidate in enumerate(candidates):
            score = self._score_pair(query_lower, query_tokens, query_bigrams, candidate, idx)
            scored.append((score, -idx, candidate))

        scored.sort(reverse=True)
        results: list[RetrievedChunk] = []
        for score, _neg_idx, item in scored[:top_k]:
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
                    score=round(score, 4),
                )
            )
        return results


class LLMReranker(Reranker):
    """Optional listwise LLM reranker with strict index validation and lexical fallback."""

    def __init__(
        self,
        settings: Settings,
        llm_client: LLMClient,
        fallback: Reranker | None = None,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client
        self.fallback = fallback or LexicalCoverageReranker()

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        if len(candidates) <= 1 or top_k <= 0:
            return candidates[: max(0, top_k)]

        blocks: list[str] = []
        for idx, item in enumerate(candidates, start=1):
            snippet = item.content.strip()
            if len(snippet) > 600:
                snippet = snippet[:597].rstrip() + "..."
            safe = wrap_untrusted_text("candidate", snippet)
            inner = safe.removeprefix("<candidate>\n").removesuffix("\n</candidate>")
            blocks.append(f'<candidate id="{idx}">\n{inner}\n</candidate>')

        user_prompt = "\n\n".join(
            [
                wrap_untrusted_text("query", query.strip()),
                "<candidates>\n" + "\n\n".join(blocks) + "\n</candidates>",
            ]
        )
        try:
            parsed = self.llm_client.generate_structured(
                system_prompt=load_prompt("rerank.md"),
                user_prompt=user_prompt,
                schema=RerankPayload,
                model=self.settings.gemini_model_fast,
                max_output_tokens=512,
                temperature=0.0,
            )
        except LLMError as exc:
            logger.warning("LLM reranker failed (%s); falling back to lexical reranker.", exc)
            return self.fallback.rerank(query, candidates, top_k=top_k)

        ordered: list[RetrievedChunk] = []
        seen: set[int] = set()
        max_idx = len(candidates)
        for raw_id in parsed.ranked_indices:
            if 1 <= raw_id <= max_idx and raw_id not in seen:
                seen.add(raw_id)
                ordered.append(candidates[raw_id - 1])
        # Append any omitted candidates in their original first-stage order.
        for idx, item in enumerate(candidates, start=1):
            if idx not in seen:
                ordered.append(item)
        return ordered[:top_k]


def build_reranker(settings: Settings, llm_client: LLMClient | None = None) -> Reranker:
    """Instantiate the configured reranker backend."""
    mode = settings.reranker_mode.strip().lower()
    if mode == "none":
        return NoneReranker()
    if mode == "llm" and llm_client is not None:
        return LLMReranker(settings, llm_client)
    return LexicalCoverageReranker()
