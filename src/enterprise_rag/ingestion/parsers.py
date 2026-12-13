"""Document parsing and text normalization."""

import re
import unicodedata
from pathlib import Path
from uuid import uuid4

import pymupdf
from docx import Document as load_docx

from enterprise_rag.ingestion.schemas import ParsedDocument, ParsedPage

SUPPORTED_TYPES = {
    ".pdf": "application/pdf",
    ".docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    ".txt": "text/plain",
}


def normalize_text(text: str) -> str:
    """Normalize extracted text without destroying paragraph boundaries."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _parse_pdf(path: Path) -> tuple[ParsedPage, ...]:
    pages = []

    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")

        for page_number, page in enumerate(pdf, start=1):
            text = normalize_text(page.get_text("text"))

            if text:
                pages.append(
                    ParsedPage(
                        page_number=page_number,
                        text=text,
                    )
                )

    if not pages:
        raise ValueError(
            "PDF contains no extractable text. "
            "Scanned PDFs require OCR, which is not implemented yet."
        )

    return tuple(pages)


def _parse_docx(path: Path) -> tuple[ParsedPage, ...]:
    document = load_docx(path)

    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]

    # Preserve table contents as searchable text.
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))

    text = normalize_text("\n".join(parts))

    if not text:
        raise ValueError("DOCX document contains no extractable text.")

    # DOCX does not provide reliable pagination through python-docx.
    return (ParsedPage(page_number=None, text=text),)


def _parse_txt(path: Path) -> tuple[ParsedPage, ...]:
    raw_text = path.read_text(encoding="utf-8-sig")
    text = normalize_text(raw_text)

    if not text:
        raise ValueError("TXT document is empty.")

    return (ParsedPage(page_number=None, text=text),)


def parse_document(
    file_path: str | Path,
    document_id: str | None = None,
) -> ParsedDocument:
    """Parse a supported document into normalized, source-aware pages."""

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_TYPES:
        raise ValueError(
            f"Unsupported file type: {extension}. Supported types: {', '.join(SUPPORTED_TYPES)}"
        )

    try:
        if extension == ".pdf":
            pages = _parse_pdf(path)
        elif extension == ".docx":
            pages = _parse_docx(path)
        else:
            pages = _parse_txt(path)

    except ValueError, FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to parse {path.name}: {exc}") from exc

    return ParsedDocument(
        document_id=document_id or uuid4().hex,
        filename=path.name,
        content_type=SUPPORTED_TYPES[extension],
        pages=pages,
    )
