"""RAG chat service powered by LangGraph, groundedness checks, citations, and SSE streaming."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from auth import get_current_user, rate_limit_ai, require_owner
from config import Settings
from llm import (
    LLMClient,
    LLMError,
    LLMOverloadedError,
    load_prompt,
    wrap_untrusted_text,
)
from models import Conversation, ConversationSource, Message, Source, User, get_db, utcnow
from rag.graph import format_overloaded_reply, run_rag_turn
from rag.vector_store import VectorSpaceMismatchError, VectorStore
from schemas import (
    ArtifactOut,
    ChatMessageRequest,
    ChatTurnResponse,
    CitationOut,
    ConversationCreateRequest,
    ConversationDetailOut,
    ConversationOut,
    ConversationUpdateRequest,
    GroundednessOut,
    MessageOut,
    MessageResponse,
)
from services.study_tools import generate_study_artifact

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

_DISTRESS_RE = re.compile(
    r"\b(kill myself|want to die|end my life|hurt myself|suicide|suicidal)\b",
    re.IGNORECASE,
)
_SLASH_COMMAND_RE = re.compile(r"^/(quiz|flashcards)(?:\s+(.*))?$", re.IGNORECASE)

_FALLBACK_REPLY = (
    "I couldn't reach the AI study tutor right now (the request timed out or the service is busy). "
    "Your message has been saved—please try again in a moment."
)

_SUPPORTIVE_REPLY = (
    "I'm really sorry you're going through a hard time right now. You don't have to carry this "
    "alone—please consider reaching out to someone you trust, a campus counselor, or a crisis "
    "support line right away:\n\n"
    "- **US & Canada**: Call or text **988** (Suicide & Crisis Lifeline, free & 24/7)\n"
    "- **UK**: Call **111** or Samaritans at **116 123**\n"
    "- **Elsewhere**: Contact your local emergency services or find international helplines at "
    "https://findahelpline.com/\n\n"
    "Whenever you feel ready to return to studying, I'll be here."
)


def _detect_distress_support_reply(text: str) -> str | None:
    if _DISTRESS_RE.search(text):
        return _SUPPORTIVE_REPLY
    return None


def _get_conversation_source_ids(db: Session, conversation: Conversation) -> list[str]:
    linked = list(
        db.scalars(
            select(ConversationSource.source_id).where(
                ConversationSource.conversation_id == conversation.id
            )
        ).all()
    )
    ordered: list[str] = []
    if conversation.source_id:
        ordered.append(conversation.source_id)
    for sid in linked:
        if sid not in ordered:
            ordered.append(sid)
    return ordered


def _to_message_out(msg: Message) -> MessageOut:
    citations = [CitationOut.model_validate(item) for item in (msg.citations_json or [])]
    return MessageOut(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        mode=msg.mode,
        content=msg.content,
        citations=citations,
        created_at=msg.created_at,
    )


def _to_conversation_out(db: Session, conv: Conversation) -> ConversationOut:
    return ConversationOut(
        id=conv.id,
        source_id=conv.source_id,
        source_ids=_get_conversation_source_ids(db, conv),
        title=conv.title,
        mode=conv.mode,
        rolling_summary=conv.rolling_summary,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


def _maybe_update_rolling_summary(
    conversation: Conversation,
    prior_messages: list[Message],
    settings: Settings,
    llm_client: LLMClient,
) -> list[Message]:
    """Keep recent window capped and summarize older unsummarized turns once."""
    window_size = max(2, settings.chat_history_turns * 2)
    if len(prior_messages) <= window_size:
        return prior_messages

    older = prior_messages[:-window_size]
    recent = prior_messages[-window_size:]

    start_idx = 0
    if conversation.summarized_up_to_msg_id:
        for idx, msg in enumerate(older):
            if msg.id == conversation.summarized_up_to_msg_id:
                start_idx = idx + 1
                break

    unsummarized = older[start_idx:]
    if not unsummarized:
        return recent

    turns_text = "\n".join(f"{m.role.upper()}: {m.content}" for m in unsummarized)
    user_prompt = "\n\n".join(
        [
            wrap_untrusted_text("previous_summary", conversation.rolling_summary or "None."),
            wrap_untrusted_text("older_turns", turns_text),
        ]
    )
    try:
        updated_summary = llm_client.generate(
            system_prompt=load_prompt("conversation_summary.md"),
            user_prompt=user_prompt,
            model=settings.gemini_model_fast,
            max_output_tokens=800,
            temperature=0.2,
        )
        conversation.rolling_summary = updated_summary.strip()
        conversation.summarized_up_to_msg_id = unsummarized[-1].id
    except LLMError:
        pass

    return recent


def execute_chat_turn(
    *,
    db: Session,
    conversation: Conversation,
    current_user: User,
    content: str,
    settings: Settings,
    llm_client: LLMClient,
    vector_store: VectorStore,
    status_callback=None,
) -> ChatTurnResponse:
    """Shared execution path for /messages, /messages/stream, and /voice."""
    source_ids = _get_conversation_source_ids(db, conversation)
    if not source_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This conversation has no attached study sources.",
        )
    owned_sources = [
        require_owner(db, Source, sid, current_user.id, "Source not found.") for sid in source_ids
    ]
    primary_source = owned_sources[0]

    prior_messages = list(
        db.scalars(
            select(Message)
            .where(Message.conversation_id == conversation.id, Message.user_id == current_user.id)
            .order_by(Message.created_at.asc())
        ).all()
    )

    user_msg = Message(
        conversation_id=conversation.id,
        user_id=current_user.id,
        role="user",
        mode=conversation.mode,
        content=content,
        citations_json=[],
    )
    db.add(user_msg)
    db.flush()

    supportive = _detect_distress_support_reply(content)
    slash_match = _SLASH_COMMAND_RE.match(content.strip())
    fallback_used = False
    created_artifact: ArtifactOut | None = None
    verified_citations: list[dict] = []
    retrieved_count = 0
    rewritten_query: str | None = None
    groundedness_out: GroundednessOut | None = None
    graph_trace: list[str] = []

    if slash_match is not None and supportive is None:
        if status_callback is not None:
            status_callback("slash_command")
        graph_trace = ["classify_intent", "slash_command"]
        cmd = slash_match.group(1).lower()
        topic = (slash_match.group(2) or "").strip()
        artifact_type = "quiz" if cmd == "quiz" else "flashcards"
        try:
            artifact, cached = generate_study_artifact(
                db=db,
                user_id=current_user.id,
                source=primary_source,
                artifact_type=artifact_type,
                count=5,
                topic=topic,
                conversation_id=conversation.id,
                settings=settings,
                llm_client=llm_client,
                vector_store=vector_store,
            )
            cites = (artifact.payload_json or {}).get("citations", [])
            created_artifact = ArtifactOut(
                id=artifact.id,
                source_id=artifact.source_id,
                conversation_id=artifact.conversation_id,
                artifact_type=artifact.artifact_type,
                title=artifact.title,
                payload_json=artifact.payload_json,
                citations=[CitationOut.model_validate(c) for c in cites],
                cached=cached,
                created_at=artifact.created_at,
            )
            item_key = "questions" if artifact_type == "quiz" else "cards"
            item_count = len(artifact.payload_json.get(item_key, []))
            status_word = "Loaded cached" if cached else "Generated"
            reply_text = (
                f"{status_word} **{artifact.title}** ({item_count} {item_key}). "
                "Open it in the Study Artifacts panel to practice."
            )
        except VectorSpaceMismatchError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        except LLMOverloadedError as exc:
            reply_text = format_overloaded_reply(exc)
            fallback_used = True
        except LLMError:
            reply_text = _FALLBACK_REPLY
            fallback_used = True
    else:
        recent_messages = (
            _maybe_update_rolling_summary(conversation, prior_messages, settings, llm_client)
            if supportive is None
            else prior_messages
        )
        state = run_rag_turn(
            db=db,
            user_id=current_user.id,
            source_ids=[s.id for s in owned_sources],
            question=content,
            mode=conversation.mode,
            recent_messages=recent_messages,
            rolling_summary=conversation.rolling_summary,
            distress_reply=supportive,
            settings=settings,
            llm_client=llm_client,
            vector_store=vector_store,
            status_callback=status_callback,
        )
        if state.get("mismatch_error"):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=state["mismatch_error"],
            )
        reply_text = state.get("draft_answer", _FALLBACK_REPLY)
        fallback_used = bool(state.get("fallback_used", False))
        verified_citations = state.get("verified_citations", [])
        retrieved_count = len(state.get("cited_chunks", []))
        rewritten_query = state.get("rewritten_query")
        graph_trace = state.get("trace", [])
        raw_g = state.get("groundedness")
        if raw_g is not None:
            groundedness_out = GroundednessOut.model_validate(raw_g)

    assistant_msg = Message(
        conversation_id=conversation.id,
        user_id=current_user.id,
        role="assistant",
        mode=conversation.mode,
        content=reply_text,
        citations_json=verified_citations,
    )
    db.add(assistant_msg)
    conversation.updated_at = utcnow()
    db.commit()
    db.refresh(user_msg)
    db.refresh(assistant_msg)
    db.refresh(conversation)

    return ChatTurnResponse(
        conversation_id=conversation.id,
        mode=conversation.mode,
        user_message=_to_message_out(user_msg),
        assistant_message=_to_message_out(assistant_msg),
        citations=[CitationOut.model_validate(c) for c in verified_citations],
        retrieved_chunk_count=retrieved_count,
        rewritten_query=rewritten_query,
        reranker_mode=settings.reranker_mode,
        groundedness=groundedness_out,
        graph_trace=graph_trace,
        fallback_used=fallback_used,
        rolling_summary=conversation.rolling_summary,
        artifact=created_artifact,
    )


def _format_sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _chunk_text_for_stream(text: str, chunk_size: int = 40) -> Iterator[str]:
    if not text:
        return
    words = text.split(" ")
    buf = ""
    for idx, word in enumerate(words):
        piece = word if idx == 0 else f" {word}"
        if buf and len(buf) + len(piece) > chunk_size:
            yield buf
            buf = piece
        else:
            buf += piece
    if buf:
        yield buf


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(
    body: ConversationCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationOut:
    """Create a conversation scoped to one or more owned Sources."""
    requested_ids: list[str] = []
    if body.source_ids:
        requested_ids.extend(body.source_ids)
    if body.source_id and body.source_id not in requested_ids:
        requested_ids.insert(0, body.source_id)
    if not requested_ids:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide source_id or source_ids to create a conversation.",
        )

    sources = [
        require_owner(db, Source, sid, current_user.id, "Source not found.")
        for sid in requested_ids
    ]
    primary = sources[0]
    default_title = (
        f"{body.mode.title()}: {primary.title}"
        if len(sources) == 1
        else f"{body.mode.title()}: {primary.title} (+{len(sources) - 1} more)"
    )
    title = body.title.strip() or default_title[:200]
    conversation = Conversation(
        user_id=current_user.id,
        source_id=primary.id,
        title=title,
        mode=body.mode,
    )
    db.add(conversation)
    db.flush()
    for src in sources:
        db.add(ConversationSource(conversation_id=conversation.id, source_id=src.id))
    db.commit()
    db.refresh(conversation)
    return _to_conversation_out(db, conversation)


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    source_id: Annotated[str | None, Query()] = None,
) -> list[ConversationOut]:
    """List conversations belonging to the authenticated user."""
    stmt = select(Conversation).where(Conversation.user_id == current_user.id)
    if source_id:
        linked_conv_ids = select(ConversationSource.conversation_id).where(
            ConversationSource.source_id == source_id
        )
        stmt = stmt.where(
            (Conversation.source_id == source_id) | (Conversation.id.in_(linked_conv_ids))
        )
    rows = db.scalars(stmt.order_by(Conversation.updated_at.desc())).all()
    return [_to_conversation_out(db, row) for row in rows]


@router.get("/{conv_id}", response_model=ConversationDetailOut)
def get_conversation(
    conv_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationDetailOut:
    """Fetch a conversation, its linked sources, and its messages with citations."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id, Message.user_id == current_user.id)
        .order_by(Message.created_at.asc())
    ).all()
    data = _to_conversation_out(db, conversation).model_dump()
    data["messages"] = [_to_message_out(m) for m in messages]
    return ConversationDetailOut(**data)


@router.patch("/{conv_id}", response_model=ConversationOut)
def update_conversation(
    conv_id: str,
    body: ConversationUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationOut:
    """Rename a conversation or switch study mode."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    if body.title is not None:
        cleaned_title = body.title.strip()
        if not cleaned_title:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Conversation title cannot be blank.",
            )
        conversation.title = cleaned_title
    if body.mode is not None:
        conversation.mode = body.mode
    conversation.updated_at = utcnow()
    db.commit()
    db.refresh(conversation)
    return _to_conversation_out(db, conversation)


@router.delete("/{conv_id}", response_model=MessageResponse)
def delete_conversation(
    conv_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Delete an owned conversation and its messages."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    db.delete(conversation)
    db.commit()
    return MessageResponse(detail="Conversation deleted.")


@router.post("/{conv_id}/messages", response_model=ChatTurnResponse)
def send_message(
    conv_id: str,
    body: ChatMessageRequest,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
) -> ChatTurnResponse:
    """Run one LangGraph RAG turn and return answer, citations, groundedness, and trace."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    return execute_chat_turn(
        db=db,
        conversation=conversation,
        current_user=current_user,
        content=body.content,
        settings=request.app.state.settings,
        llm_client=request.app.state.llm_client,
        vector_store=request.app.state.vector_store,
    )


@router.post("/{conv_id}/messages/stream")
def stream_message(
    conv_id: str,
    body: ChatMessageRequest,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
) -> StreamingResponse:
    """Stream SSE progress events (status -> token -> done) for a LangGraph RAG turn."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    settings: Settings = request.app.state.settings
    llm_client: LLMClient = request.app.state.llm_client
    vector_store: VectorStore = request.app.state.vector_store

    def _event_generator() -> Iterator[str]:
        statuses: list[str] = []
        try:
            turn = execute_chat_turn(
                db=db,
                conversation=conversation,
                current_user=current_user,
                content=body.content,
                settings=settings,
                llm_client=llm_client,
                vector_store=vector_store,
                status_callback=statuses.append,
            )
        except HTTPException as exc:
            yield _format_sse("error", {"status_code": exc.status_code, "detail": exc.detail})
            return

        for node_name in statuses:
            yield _format_sse("status", {"node": node_name})

        for delta in _chunk_text_for_stream(turn.assistant_message.content):
            yield _format_sse("token", {"delta": delta})

        yield _format_sse("done", turn.model_dump(mode="json"))

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
