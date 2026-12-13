"""Configurable, metadata-preserving document chunking."""

from enterprise_rag.ingestion.schemas import (
    DocumentChunk,
    ParsedDocument,
)


def chunk_document(
    document: ParsedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """
    Split a document into character-based chunks.

    Prefer whitespace boundaries while retaining source offsets,
    document identity, filename, and page numbers.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

    chunks = []

    for page in document.pages:
        text = page.text
        cursor = 0

        while cursor < len(text):
            end = min(cursor + chunk_size, len(text))

            # Prefer a word boundary instead of splitting mid-word.
            if end < len(text):
                minimum_boundary = cursor + int(chunk_size * 0.65)
                boundary = text.rfind(" ", minimum_boundary, end)

                if boundary > cursor:
                    end = boundary

            raw_text = text[cursor:end]
            chunk_text = raw_text.strip()

            if chunk_text:
                leading_whitespace = len(raw_text) - len(raw_text.lstrip())
                trailing_text = raw_text.rstrip()

                start_char = cursor + leading_whitespace
                end_char = cursor + len(trailing_text)

                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{document.document_id}:{len(chunks)}",
                        document_id=document.document_id,
                        filename=document.filename,
                        chunk_index=len(chunks),
                        page_number=page.page_number,
                        text=chunk_text,
                        start_char=start_char,
                        end_char=end_char,
                    )
                )

            if end >= len(text):
                break

            cursor = max(end - chunk_overlap, cursor + 1)

    return chunks
