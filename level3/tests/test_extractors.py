"""Unit tests for PDF, DOCX, Markdown, and TXT extraction and safety guardrails."""

from __future__ import annotations

import io
import zipfile

import docx
import pytest
from fpdf import FPDF

from config import Settings
from rag.extractors import DocumentExtractionError, extract_document, sanitize_display_filename


def _make_pdf(pages: list[str]) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(pdf.epw, 8, text)
    return bytes(pdf.output())


def _make_docx() -> bytes:
    doc = docx.Document()
    doc.add_heading("Cell Energy", level=1)
    doc.add_paragraph("Mitochondria synthesize ATP via oxidative phosphorylation.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Organelle"
    table.rows[0].cells[1].text = "Role"
    table.rows[1].cells[0].text = "Chloroplast"
    table.rows[1].cells[1].text = "Photosynthesis"
    doc.add_heading("Cell Division", level=2)
    doc.add_paragraph("Mitosis creates two identical diploid daughter cells.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_extract_multipage_pdf_preserves_page_numbers() -> None:
    settings = Settings(_env_file=None)
    raw = _make_pdf(
        [
            "Page one covers photosynthesis inside plant chloroplasts with chlorophyll pigments.",
            "Page two covers cellular respiration in mitochondria producing ATP molecules.",
        ]
    )
    extracted = extract_document("biology.pdf", raw, settings)
    assert extracted.source_type == "pdf"
    assert extracted.page_count == 2
    assert len(extracted.segments) == 2
    assert extracted.segments[0].page_number == 1
    assert extracted.segments[1].page_number == 2
    assert "photosynthesis" in extracted.segments[0].text.lower()
    assert "mitochondria" in extracted.segments[1].text.lower()


def test_extract_pdf_rejects_corrupt_and_scanned_and_over_page_cap() -> None:
    settings = Settings(_env_file=None, max_pdf_pages=2)

    with pytest.raises(DocumentExtractionError) as bad_header:
        extract_document("fake.pdf", b"not a real pdf at all", settings)
    assert bad_header.value.status_code == 422

    blank_pdf = _make_pdf(["", "   "])
    with pytest.raises(DocumentExtractionError) as scanned:
        extract_document("scanned.pdf", blank_pdf, settings)
    assert scanned.value.status_code == 422
    assert "scanned" in scanned.value.detail.lower()

    too_many = _make_pdf(["One " * 15, "Two " * 15, "Three " * 15])
    with pytest.raises(DocumentExtractionError) as cap:
        extract_document("big.pdf", too_many, settings)
    assert cap.value.status_code == 413


def test_extract_docx_preserves_headings_and_tables() -> None:
    settings = Settings(_env_file=None)
    extracted = extract_document("notes.docx", _make_docx(), settings)
    assert extracted.source_type == "docx"
    assert len(extracted.segments) == 2
    assert extracted.segments[0].section_heading == "Cell Energy"
    assert "Chloroplast | Photosynthesis" in extracted.segments[0].text
    assert extracted.segments[1].section_heading == "Cell Division"


def test_extract_docx_blocks_zip_bomb_and_missing_document_xml() -> None:
    settings = Settings(_env_file=None, max_docx_uncompressed_mb=1)

    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("hello.txt", "not a docx")
    with pytest.raises(DocumentExtractionError) as missing:
        extract_document("bad.docx", bad_buf.getvalue(), settings)
    assert missing.value.status_code == 422

    bomb_buf = io.BytesIO()
    with zipfile.ZipFile(bomb_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "A" * (2 * 1024 * 1024))
    with pytest.raises(DocumentExtractionError) as bomb:
        extract_document("bomb.docx", bomb_buf.getvalue(), settings)
    assert bomb.value.status_code == 413


def test_extract_markdown_tracks_headings_and_ignores_code_fence_comments() -> None:
    settings = Settings(_env_file=None)
    md = (
        "# Introduction\n\n"
        "This section explains the core idea clearly for students.\n\n"
        "```python\n# not a heading\nx = 1\n```\n\n"
        "## Details\n\n"
        "Here are the deeper details supporting the main concept."
    )
    extracted = extract_document("guide.md", md.encode("utf-8"), settings)
    assert extracted.source_type == "md"
    assert [s.section_heading for s in extracted.segments] == ["Introduction", "Details"]
    assert "# not a heading" in extracted.segments[0].text


def test_extract_rejects_bad_extension_empty_and_invalid_utf8() -> None:
    settings = Settings(_env_file=None)

    with pytest.raises(DocumentExtractionError) as bad_ext:
        extract_document("script.exe", b"binary", settings)
    assert bad_ext.value.status_code == 422

    with pytest.raises(DocumentExtractionError) as empty:
        extract_document("notes.txt", b"", settings)
    assert empty.value.status_code == 422

    with pytest.raises(DocumentExtractionError) as bad_utf8:
        extract_document("notes.txt", b"\xff\xfe\x00\x80", settings)
    assert bad_utf8.value.status_code == 422


def test_sanitize_display_filename_strips_paths_and_control_chars() -> None:
    assert sanitize_display_filename("../../evil/secret\x00notes.pdf") == "secretnotes.pdf"
    assert sanitize_display_filename("C:\\Users\\test\\lecture 1.docx") == "lecture 1.docx"
