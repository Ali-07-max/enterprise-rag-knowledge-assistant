"""Data structures used throughout document ingestion."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """Extracted text and its original source location."""

    page_number: int | None
    text: str


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Normalized representation of an uploaded document."""

    document_id: str
    filename: str
    content_type: str
    pages: tuple[ParsedPage, ...]


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A searchable document segment with source metadata."""

    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    page_number: int | None
    text: str
    start_char: int
    end_char: int
