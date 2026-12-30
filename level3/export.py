"""Single exporter module supporting Markdown, PDF, and Word (DOCX) downloads."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Annotated

import docx
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from fpdf import FPDF
from sqlalchemy import select
from sqlalchemy.orm import Session

from auth import get_current_user, require_owner
from models import Artifact, Conversation, Message, User, get_db
from schemas import ExportFormat, ExportRequest

router = APIRouter(prefix="/api/export", tags=["export"])

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
_LATIN1_REPLACEMENTS = str.maketrans(
    {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2026": "...",
        "\u00a0": " ",
    }
)


@dataclass(frozen=True)
class ExportSection:
    """One logical block in an exported study document."""

    heading: str
    paragraphs: list[str]


@dataclass(frozen=True)
class ExportDocument:
    """Normalized representation rendered to MD, PDF, or DOCX."""

    title: str
    subtitle: str
    sections: list[ExportSection]


def sanitize_filename(name: str, ext: str) -> str:
    """Create a safe ASCII attachment filename."""
    stem = _FILENAME_SAFE_RE.sub("-", name.strip()).strip("-.") or "study-export"
    return f"{stem[:60]}.{ext}"


def _pdf_safe_text(text: str) -> str:
    normalized = text.translate(_LATIN1_REPLACEMENTS)
    return normalized.encode("latin-1", "replace").decode("latin-1")


def _build_messages_document(
    title: str,
    subtitle: str,
    messages: list[Message],
) -> ExportDocument:
    sections: list[ExportSection] = []
    for msg in messages:
        speaker = "Student" if msg.role == "user" else f"Assistant ({msg.mode})"
        timestamp = msg.created_at.strftime("%Y-%m-%d %H:%M UTC") if msg.created_at else ""
        heading = f"{speaker} — {timestamp}" if timestamp else speaker
        paragraphs = [msg.content]
        if msg.citations_json:
            cite_lines = [
                f"  [{c.get('label', '?')}] {c.get('filename') or c.get('source_title', 'Source')} "
                f"({c.get('location', 'excerpt')})"
                for c in msg.citations_json
            ]
            paragraphs.append("Sources:\n" + "\n".join(cite_lines))
        sections.append(ExportSection(heading=heading, paragraphs=paragraphs))
    return ExportDocument(title=title, subtitle=subtitle, sections=sections)


def _build_artifact_document(artifact: Artifact) -> ExportDocument:
    payload = artifact.payload_json or {}
    sections: list[ExportSection] = []
    if artifact.artifact_type == "quiz":
        for idx, q in enumerate(payload.get("questions", []), start=1):
            lines = [q.get("question", "")]
            for opt_idx, opt in enumerate(q.get("options", []), start=1):
                lines.append(f"  {opt_idx}. {opt}")
            lines.append(f"Answer: {q.get('correct_answer', '')}")
            if q.get("explanation"):
                lines.append(f"Explanation: {q['explanation']}")
            sections.append(ExportSection(heading=f"Question {idx}", paragraphs=lines))
    else:
        for idx, card in enumerate(payload.get("cards", []), start=1):
            lines = [f"Front: {card.get('front', '')}", f"Back: {card.get('back', '')}"]
            if card.get("hint"):
                lines.append(f"Hint: {card['hint']}")
            sections.append(ExportSection(heading=f"Card {idx}", paragraphs=lines))

    citations = payload.get("citations") or []
    if citations:
        cite_lines = [
            f"[{c.get('label', '?')}] {c.get('filename') or c.get('source_title', 'Source')} "
            f"({c.get('location', 'excerpt')})"
            for c in citations
        ]
        sections.append(ExportSection(heading="Sources", paragraphs=cite_lines))

    return ExportDocument(
        title=artifact.title,
        subtitle=f"Artifact type: {artifact.artifact_type}",
        sections=sections,
    )


def render_markdown(doc: ExportDocument) -> bytes:
    """Render an ExportDocument to UTF-8 Markdown bytes."""
    lines = [f"# {doc.title}", "", f"_{doc.subtitle}_", ""]
    for sec in doc.sections:
        lines.append(f"## {sec.heading}")
        lines.append("")
        lines.extend(sec.paragraphs)
        lines.append("")
    return "\n".join(lines).encode("utf-8")


def render_pdf(doc: ExportDocument) -> bytes:
    """Render an ExportDocument to PDF bytes using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    width = pdf.epw

    def _write_block(height: float, text: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(width, height, _pdf_safe_text(text), new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 16)
    _write_block(8, doc.title)
    pdf.set_font("Helvetica", "I", 10)
    _write_block(6, doc.subtitle)
    pdf.ln(4)

    for sec in doc.sections:
        pdf.set_font("Helvetica", "B", 12)
        _write_block(7, sec.heading)
        pdf.set_font("Helvetica", "", 11)
        for para in sec.paragraphs:
            _write_block(6, para)
        pdf.ln(3)

    return bytes(pdf.output())


def render_docx(doc: ExportDocument) -> bytes:
    """Render an ExportDocument to Word (.docx) bytes using python-docx."""
    word_doc = docx.Document()
    word_doc.add_heading(doc.title, level=1)
    subtitle_para = word_doc.add_paragraph(doc.subtitle)
    subtitle_para.runs[0].italic = True

    for sec in doc.sections:
        word_doc.add_heading(sec.heading, level=2)
        for para in sec.paragraphs:
            word_doc.add_paragraph(para)

    buffer = io.BytesIO()
    word_doc.save(buffer)
    return buffer.getvalue()


def render_document(doc: ExportDocument, fmt: ExportFormat) -> tuple[bytes, str]:
    """Dispatch rendering to md, pdf, or docx and return (bytes, media_type)."""
    if fmt == "md":
        return render_markdown(doc), "text/markdown; charset=utf-8"
    if fmt == "pdf":
        return render_pdf(doc), "application/pdf"
    return (
        render_docx(doc),
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


def _load_export_document(db: Session, user_id: str, body: ExportRequest) -> ExportDocument:
    if body.target_type == "conversation":
        if not body.conversation_id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="conversation_id is required when exporting a conversation.",
            )
        conv = require_owner(
            db, Conversation, body.conversation_id, user_id, "Conversation not found."
        )
        messages = list(
            db.scalars(
                select(Message)
                .where(Message.conversation_id == conv.id, Message.user_id == user_id)
                .order_by(Message.created_at.asc())
            ).all()
        )
        return _build_messages_document(
            title=conv.title,
            subtitle=f"Study Companion Session ({conv.mode} mode, {len(messages)} messages)",
            messages=messages,
        )

    if body.target_type == "messages":
        ids = body.message_ids or []
        if not ids:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Select at least one message to export.",
            )
        messages = list(
            db.scalars(
                select(Message)
                .where(Message.id.in_(ids), Message.user_id == user_id)
                .order_by(Message.created_at.asc())
            ).all()
        )
        if len(messages) != len(set(ids)):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="One or more requested messages were not found.",
            )
        return _build_messages_document(
            title="Selected Study Messages",
            subtitle=f"{len(messages)} selected messages",
            messages=messages,
        )

    if not body.artifact_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="artifact_id is required when exporting an artifact.",
        )
    artifact = require_owner(db, Artifact, body.artifact_id, user_id, "Artifact not found.")
    return _build_artifact_document(artifact)


@router.post("")
def export_study_content(
    body: ExportRequest,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> Response:
    """Export a conversation, selected messages, or artifact as MD, PDF, or DOCX."""
    doc = _load_export_document(db, current_user.id, body)
    content_bytes, media_type = render_document(doc, body.format)
    filename = sanitize_filename(doc.title, body.format)
    return Response(
        content=content_bytes,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
