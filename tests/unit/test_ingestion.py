"""Tests for document parsing and chunking."""

import pymupdf as fitz
import pytest
from docx import Document

from enterprise_rag.ingestion.chunking import chunk_document
from enterprise_rag.ingestion.parsers import parse_document
from enterprise_rag.ingestion.schemas import ParsedDocument, ParsedPage


def test_parse_txt(tmp_path):
    path = tmp_path / "handbook.txt"
    path.write_text(
        "Annual leave   policy.\n\nEmployees receive leave.",
        encoding="utf-8",
    )

    document = parse_document(path, document_id="test-document")

    assert document.document_id == "test-document"
    assert document.filename == "handbook.txt"
    assert document.pages[0].page_number is None
    assert "Annual leave policy." in document.pages[0].text


def test_parse_docx_with_table(tmp_path):
    path = tmp_path / "handbook.docx"

    document = Document()
    document.add_paragraph("Employee handbook")

    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Annual Leave"
    table.rows[0].cells[1].text = "20 days"

    document.save(path)

    parsed = parse_document(path)

    assert "Employee handbook" in parsed.pages[0].text
    assert "Annual Leave" in parsed.pages[0].text
    assert "20 days" in parsed.pages[0].text


def test_parse_pdf_preserves_page_numbers(tmp_path):
    path = tmp_path / "handbook.pdf"

    pdf = fitz.open()

    first = pdf.new_page()
    first.insert_text((72, 72), "Company introduction")

    second = pdf.new_page()
    second.insert_text((72, 72), "Annual leave policy")

    pdf.save(path)
    pdf.close()

    parsed = parse_document(path)

    assert len(parsed.pages) == 2
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[1].page_number == 2
    assert "Annual leave policy" in parsed.pages[1].text


def test_reject_unsupported_file(tmp_path):
    path = tmp_path / "document.csv"
    path.write_text("some,data")

    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_document(path)


def test_reject_empty_txt(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   \n  ")

    with pytest.raises(ValueError, match="empty"):
        parse_document(path)


def test_chunk_document_preserves_metadata_and_overlap():
    document = ParsedDocument(
        document_id="doc-123",
        filename="policy.pdf",
        content_type="application/pdf",
        pages=(
            ParsedPage(
                page_number=4,
                text=" ".join(f"word{i}" for i in range(120)),
            ),
        ),
    )

    chunks = chunk_document(
        document,
        chunk_size=100,
        chunk_overlap=20,
    )

    assert len(chunks) > 1
    assert all(chunk.document_id == "doc-123" for chunk in chunks)
    assert all(chunk.filename == "policy.pdf" for chunk in chunks)
    assert all(chunk.page_number == 4 for chunk in chunks)
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)

    # The second chunk begins before the first chunk ends.
    assert chunks[1].start_char < chunks[0].end_char


def test_chunking_validates_configuration():
    document = ParsedDocument(
        document_id="doc-1",
        filename="test.txt",
        content_type="text/plain",
        pages=(ParsedPage(page_number=None, text="Some content"),),
    )

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size=0)
