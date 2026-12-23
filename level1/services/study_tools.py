"""Quiz and flashcard generation with schema validation and artifact caching."""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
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
from models import Artifact, Conversation, Source, User, get_db
from schemas import (
    ArtifactOut,
    FlashcardDeckPayload,
    MessageResponse,
    QuizPayload,
    StudyToolRequest,
)
from services.sources import build_source_context

router = APIRouter(tags=["study-tools"])

ArtifactType = Literal["quiz", "flashcards"]


def _artifact_input_hash(
    source_hash: str,
    artifact_type: ArtifactType,
    count: int,
    topic: str,
) -> str:
    raw_key = f"{source_hash}:{artifact_type}:{count}:{topic.strip().lower()}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _to_artifact_out(artifact: Artifact, *, cached: bool = False) -> ArtifactOut:
    data = ArtifactOut.model_validate(artifact).model_dump()
    data["cached"] = cached
    return ArtifactOut(**data)


def generate_study_artifact(
    *,
    db: Session,
    user_id: str,
    source: Source,
    artifact_type: ArtifactType,
    count: int,
    topic: str,
    conversation_id: str | None,
    settings: Settings,
    llm_client: LLMClient,
) -> tuple[Artifact, bool]:
    """Generate or load a cached quiz/flashcard artifact for the given source."""
    if conversation_id is not None:
        require_owner(db, Conversation, conversation_id, user_id, "Conversation not found.")

    clean_topic = topic.strip()
    input_hash = _artifact_input_hash(source.content_hash, artifact_type, count, clean_topic)

    existing = db.scalar(
        select(Artifact).where(
            Artifact.user_id == user_id,
            Artifact.source_id == source.id,
            Artifact.artifact_type == artifact_type,
            Artifact.input_hash == input_hash,
        )
    )
    if existing is not None:
        return existing, True

    source_context = build_source_context(source, clean_topic or artifact_type)
    prompt_file = "quiz.md" if artifact_type == "quiz" else "flashcards.md"
    schema_cls = QuizPayload if artifact_type == "quiz" else FlashcardDeckPayload

    item_noun = "questions" if artifact_type == "quiz" else "cards"
    user_prompt = "\n\n".join(
        [
            f"Requested count: EXACTLY {count} {item_noun}.",
            wrap_untrusted_text("focus_topic", clean_topic or "General coverage of all concepts"),
            wrap_untrusted_text("study_material", source_context),
        ]
    )

    payload = llm_client.generate_structured(
        system_prompt=load_prompt(prompt_file),
        user_prompt=user_prompt,
        schema=schema_cls,
        model=settings.gemini_model_fast,
        max_output_tokens=4096,
        temperature=0.25,
    )

    artifact = Artifact(
        user_id=user_id,
        source_id=source.id,
        conversation_id=conversation_id,
        artifact_type=artifact_type,
        title=payload.title[:200],
        input_hash=input_hash,
        payload_json=payload.model_dump(),
    )
    db.add(artifact)
    db.commit()
    db.refresh(artifact)
    return artifact, False


def _handle_tool_endpoint(
    *,
    source_id: str,
    artifact_type: ArtifactType,
    body: StudyToolRequest,
    request: Request,
    current_user: User,
    db: Session,
) -> ArtifactOut:
    source = require_owner(db, Source, source_id, current_user.id, "Source not found.")
    try:
        artifact, cached = generate_study_artifact(
            db=db,
            user_id=current_user.id,
            source=source,
            artifact_type=artifact_type,
            count=body.count,
            topic=body.topic,
            conversation_id=body.conversation_id,
            settings=request.app.state.settings,
            llm_client=request.app.state.llm_client,
        )
    except LLMOverloadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc).strip() or ALL_MODELS_OVERLOADED_MESSAGE,
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not generate study cards right now. Please try again in a moment.",
        ) from exc
    return _to_artifact_out(artifact, cached=cached)


@router.post("/api/sources/{source_id}/quiz", response_model=ArtifactOut)
def create_quiz(
    source_id: str,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
    body: StudyToolRequest | None = None,
) -> ArtifactOut:
    """Generate or fetch a cached structured quiz for a source."""
    return _handle_tool_endpoint(
        source_id=source_id,
        artifact_type="quiz",
        body=body or StudyToolRequest(),
        request=request,
        current_user=current_user,
        db=db,
    )


@router.post("/api/sources/{source_id}/flashcards", response_model=ArtifactOut)
def create_flashcards(
    source_id: str,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
    body: StudyToolRequest | None = None,
) -> ArtifactOut:
    """Generate or fetch a cached flashcard deck for a source."""
    return _handle_tool_endpoint(
        source_id=source_id,
        artifact_type="flashcards",
        body=body or StudyToolRequest(),
        request=request,
        current_user=current_user,
        db=db,
    )


@router.get("/api/artifacts", response_model=list[ArtifactOut])
def list_artifacts(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    source_id: Annotated[str | None, Query()] = None,
) -> list[ArtifactOut]:
    """List saved quiz and flashcard artifacts belonging to the authenticated user."""
    stmt = select(Artifact).where(Artifact.user_id == current_user.id)
    if source_id:
        stmt = stmt.where(Artifact.source_id == source_id)
    rows = db.scalars(stmt.order_by(Artifact.created_at.desc())).all()
    return [_to_artifact_out(row) for row in rows]


@router.delete("/api/artifacts/{artifact_id}", response_model=MessageResponse)
def delete_artifact(
    artifact_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Delete one artifact owned by the authenticated user."""
    artifact = require_owner(db, Artifact, artifact_id, current_user.id, "Artifact not found.")
    db.delete(artifact)
    db.commit()
    return MessageResponse(detail="Artifact deleted.")
