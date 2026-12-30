"""Optional voice assistant endpoints (STT via Gemini multimodal audio input).

Text-to-speech (TTS) can run directly in the browser via `window.speechSynthesis`
with zero extra server cost or heavy local dependencies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session

from auth import rate_limit_ai, require_owner
from config import Settings
from llm import LLMError, LLMOverloadedError, load_prompt
from models import Conversation, User, get_db
from schemas import ChatTurnResponse, VoiceTranscriptOut
from services.chat import execute_chat_turn

router = APIRouter(tags=["voice"])

ALLOWED_AUDIO_EXTENSIONS: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".webm": "audio/webm",
    ".flac": "audio/flac",
}


async def _read_and_transcribe(
    file: UploadFile,
    request: Request,
) -> VoiceTranscriptOut:
    settings: Settings = request.app.state.settings
    if not settings.voice_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Voice input is disabled on this server.",
        )

    ext = Path(file.filename or "").suffix.lower()
    mime_type = ALLOWED_AUDIO_EXTENSIONS.get(ext)
    if mime_type is None:
        allowed = ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unsupported audio format '{ext or 'unknown'}'. Allowed: {allowed}.",
        )

    max_bytes = settings.max_audio_mb * 1024 * 1024
    audio_bytes = await file.read(max_bytes + 1)
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Uploaded audio file is empty.",
        )
    if len(audio_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio file exceeds the {settings.max_audio_mb} MB limit.",
        )

    llm_client = request.app.state.llm_client
    try:
        transcript = llm_client.transcribe_audio(
            audio_bytes,
            mime_type=mime_type,
            prompt=load_prompt("audio_transcribe.md"),
            model=settings.gemini_model_fast,
        )
    except LLMOverloadedError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Audio transcription failed: {exc}",
        ) from exc

    return VoiceTranscriptOut(
        transcript=transcript.strip(),
        mime_type=mime_type,
        model_used=getattr(llm_client, "last_model_used", None),
    )


@router.post("/api/voice/transcribe", response_model=VoiceTranscriptOut)
async def transcribe_voice(
    request: Request,
    _current_user: Annotated[User, Depends(rate_limit_ai)],
    file: Annotated[UploadFile, File(...)],
) -> VoiceTranscriptOut:
    """Transcribe an uploaded audio clip into text using Gemini multimodal STT."""
    return await _read_and_transcribe(file, request)


@router.post("/api/conversations/{conv_id}/voice", response_model=ChatTurnResponse)
async def send_voice_message(
    conv_id: str,
    request: Request,
    current_user: Annotated[User, Depends(rate_limit_ai)],
    db: Annotated[Session, Depends(get_db)],
    file: Annotated[UploadFile, File(...)],
) -> ChatTurnResponse:
    """Transcribe audio and send the transcript directly through the LangGraph RAG pipeline."""
    conversation = require_owner(
        db, Conversation, conv_id, current_user.id, "Conversation not found."
    )
    transcribed = await _read_and_transcribe(file, request)
    if not transcribed.transcript:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Could not detect speech in the uploaded audio clip.",
        )
    return execute_chat_turn(
        db=db,
        conversation=conversation,
        current_user=current_user,
        content=transcribed.transcript,
        settings=request.app.state.settings,
        llm_client=request.app.state.llm_client,
        vector_store=request.app.state.vector_store,
    )
