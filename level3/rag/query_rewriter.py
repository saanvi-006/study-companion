"""Conversation-aware query rewriting for follow-up RAG questions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from config import Settings
from llm import LLMClient, LLMError, load_prompt, wrap_untrusted_text
from models import Message

_PRONOUN_RE = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|he|him|his|she|her|"
    r"former|latter|above|earlier|previous|same)\b",
    re.IGNORECASE,
)
_CONTINUATION_RE = re.compile(
    r"^(and|but|so|also|then|or|what about|how about|why|how come|"
    r"explain more|elaborate|tell me more|more details?|give an? example|"
    r"compare them|the (?:first|second|third|other|next|last))\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"\S+")
_PREFIX_RE = re.compile(r"^(?:rewritten(?:\s+search)?\s+query|search\s+query|query)\s*:\s*", re.I)


@dataclass(frozen=True)
class RewriteResult:
    """Result of query rewriting with diagnostic metadata."""

    original_query: str
    search_query: str
    rewritten: bool
    reason: str


def needs_rewrite(query: str, *, has_history: bool) -> tuple[bool, str]:
    """Return whether a query looks context-dependent enough to justify an LLM rewrite."""
    cleaned = query.strip()
    if not cleaned:
        return False, "empty"
    if not has_history:
        return False, "no_history"
    if _CONTINUATION_RE.search(cleaned):
        return True, "continuation"
    if _PRONOUN_RE.search(cleaned):
        return True, "pronoun_reference"
    if len(_WORD_RE.findall(cleaned)) <= 4:
        return True, "short_followup"
    return False, "standalone"


def _clean_rewritten_query(raw: str, fallback: str) -> str:
    line = next((part.strip() for part in raw.splitlines() if part.strip()), "")
    line = _PREFIX_RE.sub("", line).strip()
    line = line.strip("\"'`").strip()
    if not line:
        return fallback
    return line[:400]


def _format_history_for_rewrite(messages: list[Message], max_messages: int) -> str:
    if not messages:
        return "No prior messages."
    trimmed = messages[-max(1, max_messages) :]
    lines: list[str] = []
    for msg in trimmed:
        snippet = msg.content.strip()
        if len(snippet) > 400:
            snippet = snippet[:397].rstrip() + "..."
        lines.append(f"{msg.role.upper()}: {snippet}")
    return "\n".join(lines)


def rewrite_query(
    *,
    query: str,
    recent_messages: list[Message],
    settings: Settings,
    llm_client: LLMClient,
    enabled: bool | None = None,
) -> RewriteResult:
    """Rewrite a follow-up question into a standalone search query (with safe fallback)."""
    cleaned_query = query.strip()
    is_enabled = settings.query_rewrite_enabled if enabled is None else enabled
    if not is_enabled:
        return RewriteResult(
            original_query=cleaned_query,
            search_query=cleaned_query,
            rewritten=False,
            reason="disabled",
        )

    should_rewrite, reason = needs_rewrite(cleaned_query, has_history=bool(recent_messages))
    if not should_rewrite:
        return RewriteResult(
            original_query=cleaned_query,
            search_query=cleaned_query,
            rewritten=False,
            reason=reason,
        )

    history_text = _format_history_for_rewrite(
        recent_messages,
        max_messages=settings.query_rewrite_max_history_messages,
    )
    user_prompt = "\n\n".join(
        [
            wrap_untrusted_text("recent_history", history_text),
            wrap_untrusted_text("student_message", cleaned_query),
        ]
    )
    try:
        raw_reply = llm_client.generate(
            system_prompt=load_prompt("query_rewrite.md"),
            user_prompt=user_prompt,
            model=settings.gemini_model_fast,
            max_output_tokens=256,
            temperature=0.1,
        )
    except LLMError:
        return RewriteResult(
            original_query=cleaned_query,
            search_query=cleaned_query,
            rewritten=False,
            reason="llm_fallback",
        )

    rewritten = _clean_rewritten_query(raw_reply, cleaned_query)
    changed = rewritten.lower() != cleaned_query.lower()
    return RewriteResult(
        original_query=cleaned_query,
        search_query=rewritten,
        rewritten=changed,
        reason=reason if changed else "unchanged",
    )
