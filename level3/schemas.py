"""Pydantic v2 request and response schemas for Study Companion Level 1."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SignupRequest(BaseModel):
    """Account registration payload."""

    email: str = Field(min_length=5, max_length=255)
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=100)

    @field_validator("email")
    @classmethod
    def validate_email_format(cls, value: str) -> str:
        cleaned = value.strip().lower()
        local, sep, domain = cleaned.partition("@")
        if not sep or not local or "." not in domain or " " in cleaned:
            raise ValueError("Please enter a valid email address.")
        return cleaned

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Display name cannot be blank.")
        return cleaned


class LoginRequest(BaseModel):
    """User login credentials payload."""

    email: str = Field(min_length=3, max_length=255)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value: str) -> str:
        return value.strip().lower()


class UserOut(BaseModel):
    """Public user profile returned to authenticated clients."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    display_name: str
    created_at: datetime


class TokenResponse(BaseModel):
    """JWT access token response."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserOut


class MessageResponse(BaseModel):
    """Simple confirmation payload."""

    detail: str


class InputQualityResult(BaseModel):
    """Structured LLM output for borderline input validation."""

    is_valid_study_material: bool
    reason: str = Field(max_length=300)


class SectionDigest(BaseModel):
    """Structured summary of one section of a long study source."""

    index: int = 0
    title: str = Field(min_length=1, max_length=150)
    summary: str = Field(min_length=1, max_length=2000)
    key_terms: list[str] = Field(default_factory=list, max_length=12)


class DigestPayload(BaseModel):
    """Cached study digest stored on long sources."""

    overall_summary: str
    key_concepts: list[str] = Field(default_factory=list)
    sections: list[SectionDigest] = Field(default_factory=list)


class SourceCreateRequest(BaseModel):
    """Pasted text source submission payload."""

    title: str = Field(default="", max_length=200)
    raw_text: str


class CitationOut(BaseModel):
    """Server-verified citation pointing back to a retrieved document chunk."""

    label: str
    chunk_id: str
    source_id: str
    source_title: str
    filename: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str | None = None
    location: str
    excerpt: str
    score: float


class ChunkOut(BaseModel):
    """Stored document chunk returned by the chunk inspector endpoint."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    source_id: str
    chunk_index: int
    content: str
    token_estimate: int
    page_start: int | None = None
    page_end: int | None = None
    section_heading: str | None = None
    char_start: int = 0
    char_end: int = 0
    embedding_model: str
    embedding_dim: int


class ChunkListOut(BaseModel):
    """Paginated chunk listing for a source."""

    source_id: str
    total: int
    offset: int
    limit: int
    items: list[ChunkOut] = Field(default_factory=list)


class SourceSummaryOut(BaseModel):
    """Source metadata, RAG indexing status, and optional digest summary."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    source_type: str
    filename: str | None = None
    mime_type: str = "text/plain"
    char_count: int
    estimated_tokens: int
    page_count: int | None = None
    chunk_count: int = 0
    strategy: str
    embedding_model: str | None = None
    embedding_dim: int | None = None
    index_status: str = "ready"
    digest_json: DigestPayload | None = None
    created_at: datetime


class SourceDetailOut(SourceSummaryOut):
    """Full source payload including raw text."""

    raw_text: str


ChatMode = Literal["tutor", "feynman"]


class ConversationCreateRequest(BaseModel):
    """Create a conversation scoped to one source (source_id) or multiple sources (source_ids)."""

    source_id: str | None = Field(default=None, min_length=1, max_length=36)
    source_ids: list[str] | None = Field(default=None, max_length=20)
    title: str = Field(default="", max_length=200)
    mode: ChatMode = "tutor"

    @field_validator("source_ids")
    @classmethod
    def clean_source_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            s = item.strip()
            if s and s not in seen:
                cleaned.append(s)
                seen.add(s)
        return cleaned


class ConversationUpdateRequest(BaseModel):
    """Update conversation title or study mode."""

    title: str | None = Field(default=None, max_length=200)
    mode: ChatMode | None = None


class MessageOut(BaseModel):
    """Persisted chat message with server-verified citations."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    conversation_id: str
    role: str
    mode: str
    content: str
    citations: list[CitationOut] = Field(default_factory=list)
    created_at: datetime


class ConversationOut(BaseModel):
    """Conversation metadata without full message history."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    source_id: str | None
    source_ids: list[str] = Field(default_factory=list)
    title: str
    mode: str
    rolling_summary: str
    created_at: datetime
    updated_at: datetime


class ConversationDetailOut(ConversationOut):
    """Conversation with ordered messages."""

    messages: list[MessageOut] = Field(default_factory=list)


class ChatMessageRequest(BaseModel):
    """Student chat turn payload."""

    content: str = Field(min_length=1, max_length=4000)

    @field_validator("content")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message cannot be blank.")
        return cleaned


class QuizQuestion(BaseModel):
    """Single quiz question item."""

    question: str = Field(min_length=3, max_length=600)
    question_type: Literal["mcq", "short_answer"] = "mcq"
    options: list[str] = Field(default_factory=list, max_length=6)
    correct_answer: str = Field(min_length=1, max_length=400)
    explanation: str = Field(min_length=1, max_length=600)


class QuizPayload(BaseModel):
    """Structured quiz output returned by the LLM and cached in artifacts."""

    title: str = Field(min_length=1, max_length=200)
    questions: list[QuizQuestion] = Field(min_length=1, max_length=15)


class FlashcardItem(BaseModel):
    """Single active-recall flashcard."""

    front: str = Field(min_length=1, max_length=400)
    back: str = Field(min_length=1, max_length=600)
    hint: str = Field(default="", max_length=250)


class FlashcardDeckPayload(BaseModel):
    """Structured flashcard deck output returned by the LLM and cached in artifacts."""

    title: str = Field(min_length=1, max_length=200)
    cards: list[FlashcardItem] = Field(min_length=1, max_length=20)


class StudyToolRequest(BaseModel):
    """Request to generate a quiz or flashcard deck from a source."""

    count: int = Field(default=5, ge=2, le=12)
    topic: str = Field(default="", max_length=200)
    conversation_id: str | None = Field(default=None, max_length=36)


class GroundednessOut(BaseModel):
    """Groundedness report returned with each RAG assistant reply."""

    score: float = Field(ge=0.0, le=1.0)
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    method: str = "heuristic"


class GroundednessJudgePayload(BaseModel):
    """Structured output returned by the optional LLM groundedness judge."""

    score: float = Field(ge=0.0, le=1.0)
    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list, max_length=10)


class VoiceTranscriptOut(BaseModel):
    """Audio transcription output for voice study input."""

    transcript: str
    mime_type: str
    model_used: str | None = None


class RerankPayload(BaseModel):
    """Structured output returned by the optional listwise LLM reranker."""

    ranked_indices: list[int] = Field(default_factory=list, max_length=50)


class ArtifactOut(BaseModel):
    """Saved quiz or flashcard artifact response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    source_id: str
    conversation_id: str | None = None
    artifact_type: str
    title: str
    payload_json: dict
    citations: list[CitationOut] = Field(default_factory=list)
    cached: bool = False
    created_at: datetime


class ChatTurnResponse(BaseModel):
    """Result of one chat turn including persisted messages, citations, and fallback flag."""

    conversation_id: str
    mode: str
    user_message: MessageOut
    assistant_message: MessageOut
    citations: list[CitationOut] = Field(default_factory=list)
    retrieved_chunk_count: int = 0
    rewritten_query: str | None = None
    reranker_mode: str = "none"
    groundedness: GroundednessOut | None = None
    graph_trace: list[str] = Field(default_factory=list)
    fallback_used: bool = False
    rolling_summary: str = ""
    artifact: ArtifactOut | None = None


ExportFormat = Literal["md", "pdf", "docx"]
ExportTargetType = Literal["conversation", "messages", "artifact"]
ThemeType = Literal["light", "dark"]
FontFamilyType = Literal["system", "lexend", "atkinson"]
FontSizeType = Literal["sm", "md", "lg"]
LineSpacingType = Literal["normal", "relaxed", "loose"]


class ExportRequest(BaseModel):
    """Export request for a conversation, selected messages, or an artifact."""

    format: ExportFormat
    target_type: ExportTargetType
    conversation_id: str | None = Field(default=None, max_length=36)
    message_ids: list[str] | None = Field(default=None, max_length=500)
    artifact_id: str | None = Field(default=None, max_length=36)


class UserSettingsOut(BaseModel):
    """Combined user profile and accessibility/theme preferences."""

    email: str
    display_name: str
    theme: ThemeType
    font_family: FontFamilyType
    font_size: FontSizeType
    line_spacing: LineSpacingType
    reduce_motion: bool


class UserSettingsUpdateRequest(BaseModel):
    """Partial update for profile display name and UI preferences."""

    display_name: str | None = Field(default=None, min_length=1, max_length=100)
    theme: ThemeType | None = None
    font_family: FontFamilyType | None = None
    font_size: FontSizeType | None = None
    line_spacing: LineSpacingType | None = None
    reduce_motion: bool | None = None

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Display name cannot be blank.")
        return cleaned


class ChangePasswordRequest(BaseModel):
    """Password change request requiring current password verification."""

    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=8, max_length=128)


class DeleteAccountRequest(BaseModel):
    """Account deletion confirmation payload."""

    current_password: str = Field(min_length=1, max_length=128)
