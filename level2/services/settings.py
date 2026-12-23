"""User settings, password update, full JSON data export, and account deletion."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from auth import (
    TokenRevocationStore,
    get_current_token_payload,
    get_current_user,
    hash_password,
    verify_password,
)
from models import Artifact, Conversation, Message, Source, User, UserSettings, get_db, utcnow
from schemas import (
    ChangePasswordRequest,
    DeleteAccountRequest,
    MessageResponse,
    UserSettingsOut,
    UserSettingsUpdateRequest,
)

router = APIRouter(prefix="/api/settings", tags=["settings"])


def _get_or_create_settings(db: Session, user_id: str) -> UserSettings:
    settings_row = db.get(UserSettings, user_id)
    if settings_row is None:
        settings_row = UserSettings(user_id=user_id)
        db.add(settings_row)
        db.commit()
        db.refresh(settings_row)
    return settings_row


def _to_settings_out(user: User, row: UserSettings) -> UserSettingsOut:
    return UserSettingsOut(
        email=user.email,
        display_name=user.display_name,
        theme=row.theme,  # type: ignore[arg-type]
        font_family=row.font_family,  # type: ignore[arg-type]
        font_size=row.font_size,  # type: ignore[arg-type]
        line_spacing=row.line_spacing,  # type: ignore[arg-type]
        reduce_motion=row.reduce_motion,
    )


@router.get("", response_model=UserSettingsOut)
def get_settings(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> UserSettingsOut:
    """Fetch current user's profile and UI/accessibility preferences."""
    row = _get_or_create_settings(db, current_user.id)
    return _to_settings_out(current_user, row)


@router.put("", response_model=UserSettingsOut)
def update_settings(
    body: UserSettingsUpdateRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> UserSettingsOut:
    """Update profile display name and theme/typography/motion preferences."""
    row = _get_or_create_settings(db, current_user.id)
    if body.display_name is not None:
        current_user.display_name = body.display_name
    if body.theme is not None:
        row.theme = body.theme
    if body.font_family is not None:
        row.font_family = body.font_family
    if body.font_size is not None:
        row.font_size = body.font_size
    if body.line_spacing is not None:
        row.line_spacing = body.line_spacing
    if body.reduce_motion is not None:
        row.reduce_motion = body.reduce_motion
    row.updated_at = utcnow()
    db.commit()
    db.refresh(current_user)
    db.refresh(row)
    return _to_settings_out(current_user, row)


@router.post("/change-password", response_model=MessageResponse)
def change_password(
    body: ChangePasswordRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Verify current password and store a new Argon2 password hash."""
    if not verify_password(body.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Current password is incorrect.",
        )
    current_user.password_hash = hash_password(body.new_password)
    db.commit()
    return MessageResponse(detail="Password updated successfully.")


@router.get("/export-data")
def export_user_data(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    """Export all user-owned data (excluding password hashes) as a JSON download."""
    settings_row = _get_or_create_settings(db, current_user.id)
    sources = db.scalars(select(Source).where(Source.user_id == current_user.id)).all()
    conversations = db.scalars(
        select(Conversation).where(Conversation.user_id == current_user.id)
    ).all()
    messages = db.scalars(
        select(Message).where(Message.user_id == current_user.id).order_by(Message.created_at.asc())
    ).all()
    artifacts = db.scalars(select(Artifact).where(Artifact.user_id == current_user.id)).all()

    messages_by_conv: dict[str, list[dict]] = {}
    for msg in messages:
        messages_by_conv.setdefault(msg.conversation_id, []).append(
            {
                "id": msg.id,
                "role": msg.role,
                "mode": msg.mode,
                "content": msg.content,
                "citations": msg.citations_json or [],
                "created_at": msg.created_at.isoformat() if msg.created_at else None,
            }
        )

    bundle = {
        "exported_at": utcnow().isoformat(),
        "user": {
            "id": current_user.id,
            "email": current_user.email,
            "display_name": current_user.display_name,
            "created_at": current_user.created_at.isoformat() if current_user.created_at else None,
        },
        "settings": {
            "theme": settings_row.theme,
            "font_family": settings_row.font_family,
            "font_size": settings_row.font_size,
            "line_spacing": settings_row.line_spacing,
            "reduce_motion": settings_row.reduce_motion,
        },
        "sources": [
            {
                "id": s.id,
                "title": s.title,
                "source_type": s.source_type,
                "filename": s.filename,
                "page_count": s.page_count,
                "chunk_count": s.chunk_count,
                "embedding_model": s.embedding_model,
                "raw_text": s.raw_text,
                "strategy": s.strategy,
                "digest_json": s.digest_json,
                "created_at": s.created_at.isoformat() if s.created_at else None,
            }
            for s in sources
        ],
        "conversations": [
            {
                "id": c.id,
                "source_id": c.source_id,
                "title": c.title,
                "mode": c.mode,
                "rolling_summary": c.rolling_summary,
                "created_at": c.created_at.isoformat() if c.created_at else None,
                "messages": messages_by_conv.get(c.id, []),
            }
            for c in conversations
        ],
        "artifacts": [
            {
                "id": a.id,
                "source_id": a.source_id,
                "conversation_id": a.conversation_id,
                "artifact_type": a.artifact_type,
                "title": a.title,
                "payload_json": a.payload_json,
                "created_at": a.created_at.isoformat() if a.created_at else None,
            }
            for a in artifacts
        ],
    }

    payload_bytes = json.dumps(bundle, indent=2).encode("utf-8")
    return Response(
        content=payload_bytes,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="study-companion-data.json"'},
    )


@router.delete("/account", response_model=MessageResponse)
def delete_account(
    body: DeleteAccountRequest,
    request: Request,
    payload: Annotated[dict, Depends(get_current_token_payload)],
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Confirm password, revoke current token, and cascade-delete all user data."""
    if not verify_password(body.current_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Current password is incorrect.",
        )

    revocations: TokenRevocationStore = request.app.state.token_revocations
    revocations.revoke(payload["jti"], float(payload["exp"]))
    request.app.state.vector_store.delete_user(db, user_id=current_user.id)
    db.delete(current_user)
    db.commit()
    return MessageResponse(detail="Account and all associated data deleted.")
