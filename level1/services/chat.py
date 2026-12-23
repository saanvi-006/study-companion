"""Tutor chat service: source-scoped conversations, rolling history, safety, and fallback."""

from __future__ import annotations

import re
from typing import Annotated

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
from models import Conversation, Message, Source, User, get_db, utcnow
from schemas import (
    ArtifactOut,
    ChatMessageRequest,
    ChatTurnResponse,
    ConversationCreateRequest,
    ConversationDetailOut,
    ConversationOut,
    ConversationUpdateRequest,
    MessageOut,
    MessageResponse,
)
from services.sources import build_source_context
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


def _overloaded_chat_reply(exc: LLMOverloadedError) -> str:
    detail = str(exc).strip() or ALL_MODELS_OVERLOADED_MESSAGE
    if not detail.endswith("."):
        detail += "."
    return f"{detail} Your message has been saved—please try again in a moment."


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
        # Never crash the chat turn if summary refresh fails transiently
        pass

    return recent


def _format_recent_history(messages: list[Message]) -> str:
    if not messages:
        return "No prior messages."
    return "\n".join(f"{msg.role.upper()} ({msg.mode}): {msg.content}" for msg in messages)


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(
    body: ConversationCreateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationOut:
    """Create a conversation scoped to an owned Source."""
    source = require_owner(db, Source, body.source_id, current_user.id, "Source not found.")
    title = body.title.strip() or f"{body.mode.title()}: {source.title}"[:200]
    conversation = Conversation(
        user_id=current_user.id,
        source_id=source.id,
        title=title,
        mode=body.mode,
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return ConversationOut.model_validate(conversation)


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
    source_id: Annotated[str | None, Query()] = None,
) -> list[ConversationOut]:
    """List conversations belonging to the authenticated user."""
    stmt = select(Conversation).where(Conversation.user_id == current_user.id)
    if source_id:
        stmt = stmt.where(Conversation.source_id == source_id)
    rows = db.scalars(stmt.order_by(Conversation.updated_at.desc())).all()
    return [ConversationOut.model_validate(row) for row in rows]


@router.get("/{conv_id}", response_model=ConversationDetailOut)
def get_conversation(
    conv_id: str,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> ConversationDetailOut:
    """Fetch a conversation and its persisted messages."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id, Message.user_id == current_user.id)
        .order_by(Message.created_at.asc())
    ).all()
    data = ConversationOut.model_validate(conversation).model_dump()
    data["messages"] = [MessageOut.model_validate(m) for m in messages]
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
    return ConversationOut.model_validate(conversation)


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
    """Persist user message, run tutor turn with capped history + summary, and handle fallback."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    if not conversation.source_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This conversation has no attached study source.",
        )
    source = require_owner(db, Source, conversation.source_id, current_user.id, "Source not found.")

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
        content=body.content,
    )
    db.add(user_msg)
    db.flush()

    settings: Settings = request.app.state.settings
    llm_client: LLMClient = request.app.state.llm_client

    supportive = _detect_distress_support_reply(body.content)
    slash_match = _SLASH_COMMAND_RE.match(body.content.strip())
    fallback_used = False
    created_artifact: ArtifactOut | None = None

    if supportive is not None:
        reply_text = supportive
    elif slash_match is not None:
        cmd = slash_match.group(1).lower()
        topic = (slash_match.group(2) or "").strip()
        artifact_type = "quiz" if cmd == "quiz" else "flashcards"
        try:
            artifact, cached = generate_study_artifact(
                db=db,
                user_id=current_user.id,
                source=source,
                artifact_type=artifact_type,
                count=5,
                topic=topic,
                conversation_id=conversation.id,
                settings=settings,
                llm_client=llm_client,
            )
            artifact_dict = ArtifactOut.model_validate(artifact).model_dump()
            artifact_dict["cached"] = cached
            created_artifact = ArtifactOut(**artifact_dict)
            item_key = "questions" if artifact_type == "quiz" else "cards"
            item_count = len(artifact.payload_json.get(item_key, []))
            status_word = "Loaded cached" if cached else "Generated"
            reply_text = (
                f"{status_word} **{artifact.title}** ({item_count} {item_key}). "
                "Open it in the Study Artifacts panel to practice."
            )
        except LLMOverloadedError as exc:
            reply_text = _overloaded_chat_reply(exc)
            fallback_used = True
        except LLMError:
            reply_text = _FALLBACK_REPLY
            fallback_used = True
    else:
        recent_messages = _maybe_update_rolling_summary(
            conversation, prior_messages, settings, llm_client
        )
        source_context = build_source_context(source, body.content)
        prompt_parts = [
            wrap_untrusted_text("study_material", source_context),
            wrap_untrusted_text(
                "conversation_summary",
                conversation.rolling_summary or "None yet.",
            ),
            wrap_untrusted_text("recent_history", _format_recent_history(recent_messages)),
            wrap_untrusted_text("student_message", body.content),
        ]
        prompt_file = "feynman_coach.md" if conversation.mode == "feynman" else "tutor.md"
        model_name = (
            settings.gemini_model_strong
            if conversation.mode == "feynman"
            else settings.gemini_model_fast
        )
        try:
            reply_text = llm_client.generate(
                system_prompt=load_prompt(prompt_file),
                user_prompt="\n\n".join(prompt_parts),
                model=model_name,
                max_output_tokens=4096,
                temperature=0.4,
            )
        except LLMOverloadedError as exc:
            reply_text = _overloaded_chat_reply(exc)
            fallback_used = True
        except LLMError:
            reply_text = _FALLBACK_REPLY
            fallback_used = True

    assistant_msg = Message(
        conversation_id=conversation.id,
        user_id=current_user.id,
        role="assistant",
        mode=conversation.mode,
        content=reply_text,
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
        user_message=MessageOut.model_validate(user_msg),
        assistant_message=MessageOut.model_validate(assistant_msg),
        fallback_used=fallback_used,
        rolling_summary=conversation.rolling_summary,
        artifact=created_artifact,
    )
