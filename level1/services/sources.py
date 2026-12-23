"""Source intake: validation, size estimation, sectioning, and cached study digests."""

from __future__ import annotations

import hashlib
import re
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from auth import get_current_user, rate_limit_ai, require_owner
from config import Settings
from llm import (
    ALL_MODELS_OVERLOADED_MESSAGE,
    LLMClient,
    LLMError,
    LLMOverloadedError,
    load_prompt,
    wrap_untrusted_text,
)
from models import Source, User, get_db
from schemas import (
    DigestPayload,
    InputQualityResult,
    MessageResponse,
    SectionDigest,
    SourceCreateRequest,
    SourceDetailOut,
    SourceSummaryOut,
)

_WORD_RE = re.compile(r"\S+")
_CONTEXT_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{4,}")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{14,}")
_VOWELS = frozenset("aeiouyAEIOUY")

router = APIRouter(prefix="/api/sources", tags=["sources"])


def estimate_tokens(text: str) -> int:
    """Estimate token count using ~4 characters per token."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized source text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_source_context(source: Source, query: str) -> str:
    """Return full text for short sources or digest + relevant sections for long sources."""
    if source.strategy == "whole" or not source.digest_json:
        return source.raw_text

    digest = source.digest_json
    overall = digest.get("overall_summary", "")
    concepts = ", ".join(digest.get("key_concepts", []))
    sections = digest.get("sections", [])

    query_terms = set(_CONTEXT_WORD_RE.findall(query.lower()))
    scored: list[tuple[int, int, dict]] = []
    for idx, sec in enumerate(sections):
        sec_text = (
            f"{sec.get('title', '')} {sec.get('summary', '')} {' '.join(sec.get('key_terms', []))}"
        )
        sec_terms = set(_CONTEXT_WORD_RE.findall(sec_text.lower()))
        overlap = len(query_terms & sec_terms)
        scored.append((overlap, -idx, sec))

    scored.sort(reverse=True)
    top_sections = [item[2] for item in scored[:2]]

    parts = [f"Overall Digest:\n{overall}"]
    if concepts:
        parts.append(f"Key Concepts: {concepts}")
    if top_sections:
        sec_lines = [
            f"- {sec.get('title', 'Section')}: {sec.get('summary', '')} "
            f"(Terms: {', '.join(sec.get('key_terms', []))})"
            for sec in top_sections
        ]
        parts.append("Most Relevant Sections:\n" + "\n".join(sec_lines))
    return "\n\n".join(parts)


def _normalize_text(raw_text: str) -> str:
    return raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()


def validate_study_text(
    raw_text: str,
    settings: Settings,
    llm_client: LLMClient | None = None,
) -> str:
    """Validate pasted study text for emptiness, caps, non-text noise, and gibberish."""
    cleaned = _normalize_text(raw_text)
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Please paste some study notes before submitting.",
        )

    char_count = len(cleaned)
    est_tokens = estimate_tokens(cleaned)
    if char_count > settings.max_source_chars:
        max_tokens = settings.max_source_chars // 4
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"Input is {char_count:,} characters (~{est_tokens:,} estimated tokens), "
                f"which exceeds the {settings.max_source_chars:,}-character limit "
                f"(~{max_tokens:,} tokens). Please split your notes into smaller parts."
            ),
        )

    control_chars = sum(1 for ch in cleaned if ord(ch) < 32 and ch not in "\n\t")
    if (control_chars / char_count) > 0.05:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Input appears to contain binary or non-text data. Please paste plain text.",
        )

    words = _WORD_RE.findall(cleaned)
    if char_count < 40 or len(words) < 6:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Input is too short to study from. Please paste at least 40 characters and 6 words."
            ),
        )

    if _REPEAT_CHAR_RE.search(cleaned):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Input looks like repeated characters rather than study notes.",
        )

    non_space = [ch for ch in cleaned if not ch.isspace()]
    alpha_count = sum(1 for ch in non_space if ch.isalpha())
    letter_ratio = alpha_count / max(1, len(non_space))
    if letter_ratio < 0.35:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Input contains too few letters to be readable study material.",
        )

    lower_words = [w.lower() for w in words]
    unique_word_ratio = len(set(lower_words)) / len(lower_words)
    if len(words) >= 20 and unique_word_ratio < 0.15:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Input is overly repetitive and lacks enough unique terms to study from.",
        )

    alpha_words = _ALPHA_WORD_RE.findall(cleaned)
    if len(alpha_words) >= 8:
        vowel_words = sum(1 for w in alpha_words if any(ch in _VOWELS for ch in w))
        if (vowel_words / len(alpha_words)) < 0.40:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    "Input appears to be gibberish or random keystrokes. "
                    "Please paste readable notes."
                ),
            )

    avg_word_len = sum(len(w) for w in words) / len(words)
    is_borderline = (
        letter_ratio < 0.52
        or (len(words) >= 20 and unique_word_ratio < 0.28)
        or avg_word_len > 14
        or avg_word_len < 2.2
    )
    if is_borderline and llm_client is not None:
        try:
            quality = llm_client.generate_structured(
                system_prompt=load_prompt("input_quality.md"),
                user_prompt=wrap_untrusted_text("student_input", cleaned[:1200]),
                schema=InputQualityResult,
                model=settings.gemini_model_fast,
                max_output_tokens=512,
            )
            if not quality.is_valid_study_material:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=quality.reason or "Input does not appear to be readable study notes.",
                )
        except LLMError:
            # Deterministic baseline already passed; do not block if AI check is unavailable.
            pass

    return cleaned


def split_into_sections(text: str, max_section_tokens: int) -> list[str]:
    """Split long text along paragraph boundaries within the section token budget."""
    max_chars = max(400, max_section_tokens * 4)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    sections: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        if len(para) > max_chars:
            if current_parts:
                sections.append("\n\n".join(current_parts))
                current_parts = []
                current_len = 0
            for start in range(0, len(para), max_chars):
                chunk = para[start : start + max_chars].strip()
                if chunk:
                    sections.append(chunk)
            continue

        added_len = len(para) + (2 if current_parts else 0)
        if current_len + added_len > max_chars and current_parts:
            sections.append("\n\n".join(current_parts))
            current_parts = [para]
            current_len = len(para)
        else:
            current_parts.append(para)
            current_len += added_len

    if current_parts:
        sections.append("\n\n".join(current_parts))
    return sections


def _build_digest(
    cleaned_text: str,
    settings: Settings,
    llm_client: LLMClient,
) -> DigestPayload:
    sections = split_into_sections(cleaned_text, settings.digest_section_max_tokens)
    prompt = load_prompt("digest_section.md")
    section_digests: list[SectionDigest] = []
    seen_terms: dict[str, None] = {}

    for idx, section_text in enumerate(sections):
        digest = llm_client.generate_structured(
            system_prompt=prompt,
            user_prompt=wrap_untrusted_text("study_material", section_text),
            schema=SectionDigest,
            model=settings.gemini_model_fast,
            max_output_tokens=1024,
        )
        section_digests.append(
            SectionDigest(
                index=idx,
                title=digest.title,
                summary=digest.summary,
                key_terms=digest.key_terms,
            )
        )
        for term in digest.key_terms:
            cleaned_term = term.strip()
            if cleaned_term:
                seen_terms.setdefault(cleaned_term, None)

    overall_summary = " ".join(sec.summary for sec in section_digests[:5])
    if len(section_digests) > 5:
        overall_summary += f" (+{len(section_digests) - 5} more sections summarized)"

    return DigestPayload(
        overall_summary=overall_summary.strip(),
        key_concepts=list(seen_terms.keys())[:25],
        sections=section_digests,
    )


def _derive_title(title: str, cleaned_text: str) -> str:
    stripped = title.strip()
    if stripped:
        return stripped[:200]
    first_line = cleaned_text.split("\n", 1)[0].strip()
    if len(first_line) <= 60:
        return first_line or "Untitled Notes"
    return first_line[:57].rstrip() + "..."


def create_source_for_user(
    *,
    db: Session,
    user_id: str,
    title: str,
    raw_text: str,
    settings: Settings,
    llm_client: LLMClient,
) -> Source:
    """Validate text, choose whole vs cached digest strategy, and persist the Source."""
    cleaned = validate_study_text(raw_text, settings, llm_client=llm_client)
    char_count = len(cleaned)
    est_tokens = estimate_tokens(cleaned)
    content_hash = compute_content_hash(cleaned)
    resolved_title = _derive_title(title, cleaned)

    if est_tokens <= settings.short_source_max_tokens:
        strategy = "whole"
        digest_dict = None
    else:
        strategy = "digest"
        cached = db.scalar(
            select(Source).where(
                Source.user_id == user_id,
                Source.content_hash == content_hash,
                Source.digest_json.is_not(None),
            )
        )
        if cached is not None and cached.digest_json is not None:
            digest_dict = cached.digest_json
        else:
            try:
                digest = _build_digest(cleaned, settings, llm_client)
            except LLMOverloadedError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc).strip() or ALL_MODELS_OVERLOADED_MESSAGE,
                ) from exc
            except LLMError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=(
                        "AI digest generation is temporarily unavailable. "
                        "Please try again shortly or paste a shorter excerpt."
                    ),
                ) from exc
            digest_dict = digest.model_dump()

    source = Source(
        user_id=user_id,
        title=resolved_title,
        source_type="text",
        raw_text=cleaned,
        content_hash=content_hash,
        char_count=char_count,
        estimated_tokens=est_tokens,
        strategy=strategy,
        digest_json=digest_dict,
    )
    db.add(source)
    db.commit()
    db.refresh(source)
    return source


@router.post("", response_model=SourceDetailOut, status_code=status.HTTP_201_CREATED)
def create_source(
    body: SourceCreateRequest,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
) -> SourceDetailOut:
    """Intake pasted study text, validate it, and compute/reuse digest if long."""
    source = create_source_for_user(
        db=db,
        user_id=current_user.id,
        title=body.title,
        raw_text=body.raw_text,
        settings=request.app.state.settings,
        llm_client=request.app.state.llm_client,
    )
    return SourceDetailOut.model_validate(source)


@router.get("", response_model=list[SourceSummaryOut])
def list_sources(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> list[SourceSummaryOut]:
    """List sources belonging to the authenticated user."""
    rows = db.scalars(
        select(Source).where(Source.user_id == current_user.id).order_by(Source.created_at.desc())
    ).all()
    return [SourceSummaryOut.model_validate(row) for row in rows]


@router.get("/{source_id}", response_model=SourceDetailOut)
def get_source(
    source_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> SourceDetailOut:
    """Fetch one source owned by the authenticated user."""
    source = require_owner(db, Source, source_id, current_user.id, "Source not found.")
    return SourceDetailOut.model_validate(source)


@router.delete("/{source_id}", response_model=MessageResponse)
def delete_source(
    source_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Delete one source owned by the authenticated user."""
    source = require_owner(db, Source, source_id, current_user.id, "Source not found.")
    db.delete(source)
    db.commit()
    return MessageResponse(detail="Source deleted.")
