"""Common interface for document metadata registries."""

from typing import Any, Protocol

from enterprise_rag.ingestion.schemas import DocumentChunk


class DocumentRegistry(Protocol):
    """Contract implemented by document metadata registries."""

    def initialize(self) -> None:
        """Initialize the registry schema."""
        ...

    def create_document(
        self,
        document_id: str,
        filename: str,
        stored_path: str,
        content_type: str,
    ) -> None:
        """Register a newly uploaded document."""
        ...

    def save_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Persist document chunks."""
        ...

    def mark_ready(
        self,
        document_id: str,
        chunk_count: int,
    ) -> None:
        """Mark a successfully indexed document as ready."""
        ...

    def mark_failed(
        self,
        document_id: str,
        error: str,
    ) -> None:
        """Record document processing failure."""
        ...

    def get_document(
        self,
        document_id: str,
    ) -> dict[str, Any] | None:
        """Retrieve a document record."""
        ...

    def list_documents(self) -> list[dict[str, Any]]:
        """List all registered documents."""
        ...

    def list_ready_chunks(self) -> list[DocumentChunk]:
        """Retrieve chunks belonging to ready documents."""
        ...

    def delete_chunks(self, document_id: str) -> None:
        """Delete chunks associated with a document."""
        ...

    def delete_document(self, document_id: str) -> None:
        """Delete a document and its associated metadata."""
        ...