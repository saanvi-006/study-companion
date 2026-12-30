"""Safe in-memory document extraction for PDF, DOCX, Markdown, and plain text."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import docx
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config import Settings

_BLANK_LINES_RE = re.compile(r"\n{3,}")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*```")
_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")

ALLOWED_EXTENSIONS: dict[str, tuple[str, str]] = {
    ".pdf": ("pdf", "application/pdf"),
    ".txt": ("txt", "text/plain"),
    ".md": ("md", "text/markdown"),
    ".markdown": ("md", "text/markdown"),
    ".docx": (
        "docx",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ),
}

_MAX_DOCX_ENTRIES = 10_000


class DocumentExtractionError(Exception):
    """Raised when an uploaded file fails validation or text extraction."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class ExtractedSegment:
    """Logical section or page extracted from a document."""

    text: str
    page_number: int | None = None
    section_heading: str | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized extracted representation across PDF, DOCX, MD, and TXT uploads."""

    filename: str
    source_type: str
    mime_type: str
    page_count: int | None
    segments: list[ExtractedSegment]
    full_text: str


def sanitize_display_filename(filename: str) -> str:
    """Return a clean display-only filename stripped of paths and control characters."""
    name = (filename or "uploaded-file").replace("\\", "/").split("/")[-1]
    cleaned = _CTRL_RE.sub("", name).strip()
    if not cleaned:
        return "uploaded-file"
    return cleaned[:200]


def _normalize_text(text: str) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return _BLANK_LINES_RE.sub("\n\n", normalized).strip()


def _extract_pdf(raw_bytes: bytes, settings: Settings) -> tuple[list[ExtractedSegment], int]:
    header = raw_bytes[:1024]
    if b"%PDF-" not in header:
        raise DocumentExtractionError(422, "Invalid PDF file: missing PDF header signature.")
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except (PdfReadError, ValueError, OSError) as exc:
        raise DocumentExtractionError(422, "Could not read PDF file. It may be corrupted.") from exc

    if reader.is_encrypted:
        raise DocumentExtractionError(
            422, "This PDF is password-protected. Please upload an unlocked PDF."
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise DocumentExtractionError(422, "This PDF contains no pages.")
    if page_count > settings.max_pdf_pages:
        raise DocumentExtractionError(
            413,
            f"PDF has {page_count} pages, which exceeds the {settings.max_pdf_pages}-page limit.",
        )

    segments: list[ExtractedSegment] = []
    total_non_ws = 0
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw_page_text = page.extract_text() or ""
        except Exception as exc:
            raise DocumentExtractionError(
                422, f"Failed to extract text from PDF page {idx}."
            ) from exc
        cleaned = _normalize_text(raw_page_text)
        if cleaned:
            total_non_ws += sum(1 for ch in cleaned if not ch.isspace())
            segments.append(ExtractedSegment(text=cleaned, page_number=idx))

    if total_non_ws < 40:
        raise DocumentExtractionError(
            422,
            "This PDF appears to be scanned or image-only. "
            "Please upload a text-based PDF (OCR is not enabled in Level 2).",
        )
    return segments, page_count


def _extract_docx(raw_bytes: bytes, settings: Settings) -> list[ExtractedSegment]:
    buffer = io.BytesIO(raw_bytes)
    if not zipfile.is_zipfile(buffer):
        raise DocumentExtractionError(
            422, "Invalid DOCX file: not a valid ZIP/Office document archive."
        )

    buffer.seek(0)
    max_uncompressed = settings.max_docx_uncompressed_mb * 1024 * 1024
    try:
        with zipfile.ZipFile(buffer) as archive:
            infos = archive.infolist()
            if len(infos) > _MAX_DOCX_ENTRIES:
                raise DocumentExtractionError(
                    422, "DOCX archive contains too many entries to process safely."
                )
            names = {info.filename for info in infos}
            if "word/document.xml" not in names:
                raise DocumentExtractionError(422, "Invalid DOCX file: missing word/document.xml.")
            total_uncompressed = sum(info.file_size for info in infos)
            if total_uncompressed > max_uncompressed:
                raise DocumentExtractionError(
                    413,
                    f"DOCX expands beyond the {settings.max_docx_uncompressed_mb} MB safety limit.",
                )
    except zipfile.BadZipFile as exc:
        raise DocumentExtractionError(422, "Corrupted DOCX archive.") from exc

    buffer.seek(0)
    try:
        document = docx.Document(buffer)
    except Exception as exc:
        raise DocumentExtractionError(422, "Could not parse DOCX document.") from exc

    segments: list[ExtractedSegment] = []
    current_heading: str | None = None
    current_lines: list[str] = []

    def _flush() -> None:
        if not current_lines:
            return
        body = _normalize_text("\n\n".join(current_lines))
        if body:
            segments.append(ExtractedSegment(text=body, section_heading=current_heading))
        current_lines.clear()

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                _flush()
                current_heading = text[:150]
                current_lines.append(text)
            else:
                current_lines.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            rows: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                current_lines.append("\n".join(rows))

    _flush()
    if not segments:
        raise DocumentExtractionError(422, "No readable text found in DOCX file.")
    return segments


def _extract_markdown(text: str) -> list[ExtractedSegment]:
    segments: list[ExtractedSegment] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    in_fence = False

    def _flush() -> None:
        body = _normalize_text("\n".join(current_lines))
        if body:
            segments.append(ExtractedSegment(text=body, section_heading=current_heading))
        current_lines.clear()

    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append(line)
            continue
        if not in_fence:
            match = _MD_HEADING_RE.match(line)
            if match:
                _flush()
                current_heading = match.group(2).strip()[:150]
                current_lines.append(line)
                continue
        current_lines.append(line)

    _flush()
    return segments


def extract_document(filename: str, raw_bytes: bytes, settings: Settings) -> ExtractedDocument:
    """Validate and extract normalized segments from an uploaded file in memory."""
    safe_name = sanitize_display_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise DocumentExtractionError(
            422, f"Unsupported file type '{ext or 'unknown'}'. Allowed types: {allowed}."
        )

    if not raw_bytes:
        raise DocumentExtractionError(422, "Uploaded file is empty.")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise DocumentExtractionError(
            413,
            f"File size exceeds the {settings.max_upload_mb} MB upload limit.",
        )

    source_type, mime_type = ALLOWED_EXTENSIONS[ext]
    page_count: int | None = None

    if source_type == "pdf":
        segments, page_count = _extract_pdf(raw_bytes, settings)
    elif source_type == "docx":
        segments = _extract_docx(raw_bytes, settings)
    else:
        try:
            decoded = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentExtractionError(
                422, "Text file must be UTF-8 encoded plain text or Markdown."
            ) from exc
        cleaned = _normalize_text(decoded)
        if not cleaned:
            raise DocumentExtractionError(422, "Uploaded text file contains no readable content.")
        if source_type == "md":
            segments = _extract_markdown(cleaned)
        else:
            segments = [ExtractedSegment(text=cleaned)]

    full_text = _normalize_text("\n\n".join(seg.text for seg in segments if seg.text.strip()))
    if not full_text:
        raise DocumentExtractionError(422, "No readable text could be extracted from the file.")
    if len(full_text) > settings.max_source_chars:
        raise DocumentExtractionError(
            413,
            f"Extracted text is {len(full_text):,} characters, exceeding the "
            f"{settings.max_source_chars:,}-character limit.",
        )

    return ExtractedDocument(
        filename=safe_name,
        source_type=source_type,
        mime_type=mime_type,
        page_count=page_count,
        segments=segments,
        full_text=full_text,
    )


def segments_from_plain_text(raw_text: str, *, is_markdown: bool = False) -> list[ExtractedSegment]:
    """Build segments from pasted text so Level 1 text intake also supports RAG citations."""
    cleaned = _normalize_text(raw_text)
    if not cleaned:
        return []
    if is_markdown:
        return _extract_markdown(cleaned)
    return [ExtractedSegment(text=cleaned)]
