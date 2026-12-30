"""Source intake: pasted text, file uploads (PDF/DOCX/MD/TXT), chunking, and RAG indexing."""

from __future__ import annotations

import hashlib
import re
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from sqlalchemy import func, select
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
from models import DocumentChunk, Source, User, get_db
from rag.chunker import ChunkLimitExceededError, TextChunk, chunk_segments, estimate_tokens
from rag.extractors import (
    DocumentExtractionError,
    ExtractedSegment,
    extract_document,
    segments_from_plain_text,
)
from rag.vector_store import VectorSpaceMismatchError, VectorStore
from schemas import (
    ChunkListOut,
    ChunkOut,
    InputQualityResult,
    MessageResponse,
    SourceCreateRequest,
    SourceDetailOut,
    SourceSummaryOut,
)

_WORD_RE = re.compile(r"\S+")
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{4,}")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{14,}")
_VOWELS = frozenset("aeiouyAEIOUY")

router = APIRouter(prefix="/api/sources", tags=["sources"])


def compute_content_hash(text: str) -> str:
    """Return SHA-256 hex digest of normalized source text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_text(raw_text: str) -> str:
    return raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()


def validate_study_text(
    raw_text: str,
    settings: Settings,
    llm_client: LLMClient | None = None,
) -> str:
    """Validate study text for emptiness, caps, binary noise, and gibberish."""
    cleaned = _normalize_text(raw_text)
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Please provide some study notes before submitting.",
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
            detail="Input appears to contain binary or non-text data. Please provide plain text.",
        )

    words = _WORD_RE.findall(cleaned)
    if char_count < 40 or len(words) < 6:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                "Input is too short to study from. Please provide at least 40 characters and "
                "6 words."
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
                    "Please provide readable notes."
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


def _derive_title(title: str, cleaned_text: str, filename: str | None = None) -> str:
    stripped = title.strip()
    if stripped:
        return stripped[:200]
    if filename:
        stem = filename.rsplit(".", 1)[0].strip()
        if stem:
            return stem[:200]
    first_line = cleaned_text.split("\n", 1)[0].strip()
    if len(first_line) <= 60:
        return first_line or "Untitled Notes"
    return first_line[:57].rstrip() + "..."


def _clone_cached_chunks(
    db: Session,
    *,
    user_id: str,
    target_source_id: str,
    cached_source_id: str,
    embedding_model: str,
    embedding_dim: int,
) -> list[DocumentChunk]:
    existing_rows = list(
        db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.user_id == user_id,
                DocumentChunk.source_id == cached_source_id,
                DocumentChunk.embedding_model == embedding_model,
                DocumentChunk.embedding_dim == embedding_dim,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )
    cloned: list[DocumentChunk] = []
    for row in existing_rows:
        copy = DocumentChunk(
            user_id=user_id,
            source_id=target_source_id,
            chunk_index=row.chunk_index,
            content=row.content,
            token_estimate=row.token_estimate,
            page_start=row.page_start,
            page_end=row.page_end,
            section_heading=row.section_heading,
            char_start=row.char_start,
            char_end=row.char_end,
            content_hash=row.content_hash,
            embedding_model=row.embedding_model,
            embedding_dim=row.embedding_dim,
            embedding_blob=row.embedding_blob,
        )
        db.add(copy)
        cloned.append(copy)
    db.flush()
    return cloned


def _embed_and_store_chunks(
    db: Session,
    *,
    user_id: str,
    source_id: str,
    chunks: list[TextChunk],
    settings: Settings,
    llm_client: LLMClient,
    vector_store: VectorStore,
) -> list[DocumentChunk]:
    texts = [chunk.content for chunk in chunks]
    try:
        vectors = llm_client.embed(
            texts,
            model=settings.gemini_embed_model,
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=settings.gemini_embed_dim,
        )
    except LLMOverloadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc).strip() or ALL_MODELS_OVERLOADED_MESSAGE,
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Embedding service unavailable: {exc}",
        ) from exc

    try:
        return vector_store.upsert_chunks(
            db,
            user_id=user_id,
            source_id=source_id,
            chunks=chunks,
            vectors=vectors,
            embedding_model=settings.gemini_embed_model,
            embedding_dim=settings.gemini_embed_dim,
        )
    except VectorSpaceMismatchError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


def _create_indexed_source(
    *,
    db: Session,
    user_id: str,
    title: str,
    source_type: str,
    mime_type: str,
    filename: str | None,
    page_count: int | None,
    cleaned_text: str,
    segments: list[ExtractedSegment],
    settings: Settings,
    llm_client: LLMClient,
    vector_store: VectorStore,
) -> Source:
    content_hash = compute_content_hash(cleaned_text)
    char_count = len(cleaned_text)
    est_tokens = estimate_tokens(cleaned_text)
    resolved_title = _derive_title(title, cleaned_text, filename=filename)

    try:
        chunks = chunk_segments(
            segments,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            max_chunks=settings.max_chunks_per_source,
        )
    except ChunkLimitExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc

    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="No indexable text chunks could be created from this source.",
        )

    source = Source(
        user_id=user_id,
        title=resolved_title,
        source_type=source_type,
        filename=filename,
        mime_type=mime_type,
        raw_text=cleaned_text,
        content_hash=content_hash,
        char_count=char_count,
        estimated_tokens=est_tokens,
        page_count=page_count,
        chunk_count=len(chunks),
        strategy="rag",
        embedding_model=settings.gemini_embed_model,
        embedding_dim=settings.gemini_embed_dim,
        index_status="ready",
        digest_json=None,
    )
    db.add(source)
    db.flush()

    cached = db.scalar(
        select(Source).where(
            Source.user_id == user_id,
            Source.id != source.id,
            Source.content_hash == content_hash,
            Source.embedding_model == settings.gemini_embed_model,
            Source.embedding_dim == settings.gemini_embed_dim,
            Source.chunk_count > 0,
            Source.index_status == "ready",
        )
    )

    if cached is not None:
        stored_rows = _clone_cached_chunks(
            db,
            user_id=user_id,
            target_source_id=source.id,
            cached_source_id=cached.id,
            embedding_model=settings.gemini_embed_model,
            embedding_dim=settings.gemini_embed_dim,
        )
        if stored_rows:
            source.chunk_count = len(stored_rows)
            db.commit()
            db.refresh(source)
            return source

    stored_rows = _embed_and_store_chunks(
        db,
        user_id=user_id,
        source_id=source.id,
        chunks=chunks,
        settings=settings,
        llm_client=llm_client,
        vector_store=vector_store,
    )
    source.chunk_count = len(stored_rows)
    db.commit()
    db.refresh(source)
    return source


def create_source_for_user(
    *,
    db: Session,
    user_id: str,
    title: str,
    raw_text: str,
    settings: Settings,
    llm_client: LLMClient,
    vector_store: VectorStore,
) -> Source:
    """Validate pasted study text, chunk it, embed it (with hash dedupe), and persist."""
    cleaned = validate_study_text(raw_text, settings, llm_client=llm_client)
    segments = segments_from_plain_text(cleaned, is_markdown=False)
    return _create_indexed_source(
        db=db,
        user_id=user_id,
        title=title,
        source_type="text",
        mime_type="text/plain",
        filename=None,
        page_count=None,
        cleaned_text=cleaned,
        segments=segments,
        settings=settings,
        llm_client=llm_client,
        vector_store=vector_store,
    )


@router.post("", response_model=SourceDetailOut, status_code=status.HTTP_201_CREATED)
def create_source(
    body: SourceCreateRequest,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
) -> SourceDetailOut:
    """Intake pasted study text, validate it, chunk it, and index embeddings for RAG."""
    source = create_source_for_user(
        db=db,
        user_id=current_user.id,
        title=body.title,
        raw_text=body.raw_text,
        settings=request.app.state.settings,
        llm_client=request.app.state.llm_client,
        vector_store=request.app.state.vector_store,
    )
    return SourceDetailOut.model_validate(source)


@router.post("/upload", response_model=SourceDetailOut, status_code=status.HTTP_201_CREATED)
async def upload_source(
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str, Form()] = "",
) -> SourceDetailOut:
    """Upload a PDF, DOCX, Markdown, or TXT file, extract safely, chunk, and embed."""
    settings: Settings = request.app.state.settings
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw_bytes = await file.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File size exceeds the {settings.max_upload_mb} MB upload limit.",
        )

    try:
        extracted = extract_document(file.filename or "uploaded-file", raw_bytes, settings)
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    cleaned = validate_study_text(
        extracted.full_text,
        settings,
        llm_client=request.app.state.llm_client,
    )
    source = _create_indexed_source(
        db=db,
        user_id=current_user.id,
        title=title,
        source_type=extracted.source_type,
        mime_type=extracted.mime_type,
        filename=extracted.filename,
        page_count=extracted.page_count,
        cleaned_text=cleaned,
        segments=extracted.segments,
        settings=settings,
        llm_client=request.app.state.llm_client,
        vector_store=request.app.state.vector_store,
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


@router.get("/{source_id}/chunks", response_model=ChunkListOut)
def list_source_chunks(
    source_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> ChunkListOut:
    """Paginated chunk listing for citation inspection in the frontend."""
    source = require_owner(db, Source, source_id, current_user.id, "Source not found.")
    total = int(
        db.scalar(
            select(func.count(DocumentChunk.id)).where(
                DocumentChunk.user_id == current_user.id,
                DocumentChunk.source_id == source.id,
            )
        )
        or 0
    )
    rows = list(
        db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.user_id == current_user.id,
                DocumentChunk.source_id == source.id,
            )
            .order_by(DocumentChunk.chunk_index.asc())
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return ChunkListOut(
        source_id=source.id,
        total=total,
        offset=offset,
        limit=limit,
        items=[ChunkOut.model_validate(row) for row in rows],
    )


@router.post("/{source_id}/reindex", response_model=SourceSummaryOut)
def reindex_source(
    source_id: str,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
) -> SourceSummaryOut:
    """Re-embed an owned source using the active embedding model and dimension."""
    source = require_owner(db, Source, source_id, current_user.id, "Source not found.")
    settings: Settings = request.app.state.settings
    existing_chunks = list(
        db.scalars(
            select(DocumentChunk)
            .where(
                DocumentChunk.user_id == current_user.id,
                DocumentChunk.source_id == source.id,
            )
            .order_by(DocumentChunk.chunk_index.asc())
        ).all()
    )
    if existing_chunks:
        chunks = [
            TextChunk(
                index=row.chunk_index,
                content=row.content,
                token_estimate=row.token_estimate,
                page_start=row.page_start,
                page_end=row.page_end,
                section_heading=row.section_heading,
                char_start=row.char_start,
                char_end=row.char_end,
                content_hash=row.content_hash,
            )
            for row in existing_chunks
        ]
    else:
        segments = segments_from_plain_text(
            source.raw_text, is_markdown=(source.source_type == "md")
        )
        try:
            chunks = chunk_segments(
                segments,
                chunk_size_tokens=settings.chunk_size_tokens,
                chunk_overlap_tokens=settings.chunk_overlap_tokens,
                max_chunks=settings.max_chunks_per_source,
            )
        except ChunkLimitExceededError as exc:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=str(exc),
            ) from exc

    stored = _embed_and_store_chunks(
        db,
        user_id=current_user.id,
        source_id=source.id,
        chunks=chunks,
        settings=settings,
        llm_client=request.app.state.llm_client,
        vector_store=request.app.state.vector_store,
    )
    source.chunk_count = len(stored)
    source.embedding_model = settings.gemini_embed_model
    source.embedding_dim = settings.gemini_embed_dim
    source.index_status = "ready"
    db.commit()
    db.refresh(source)
    return SourceSummaryOut.model_validate(source)


@router.delete("/{source_id}", response_model=MessageResponse)
def delete_source(
    source_id: str,
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Delete one owned source along with all of its indexed chunks and vectors."""
    source = require_owner(db, Source, source_id, current_user.id, "Source not found.")
    vector_store: VectorStore = request.app.state.vector_store
    vector_store.delete_source(db, user_id=current_user.id, source_id=source.id)
    db.delete(source)
    db.commit()
    return MessageResponse(detail="Source deleted.")
