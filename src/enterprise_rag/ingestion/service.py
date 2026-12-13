"""Document ingestion orchestration."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from enterprise_rag.ingestion.chunking import chunk_document
from enterprise_rag.ingestion.parsers import SUPPORTED_TYPES, parse_document
from enterprise_rag.retrieval.indexing import KnowledgeIndexer
from enterprise_rag.storage.sqlite_registry import SQLiteRegistry


class DocumentIngestionService:
    """Coordinate storage, parsing, chunking, and indexing."""

    def __init__(
        self,
        registry: SQLiteRegistry,
        indexer: KnowledgeIndexer,
        upload_directory: str | Path,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        max_file_bytes: int = 20 * 1024 * 1024,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Invalid chunk overlap.")

        if max_file_bytes <= 0:
            raise ValueError("Maximum file size must be positive.")

        self.registry = registry
        self.indexer = indexer
        self.upload_directory = Path(upload_directory)
        self.upload_directory.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_file_bytes = max_file_bytes

    def ingest_bytes(
        self,
        content: bytes,
        original_filename: str,
    ) -> dict:
        """Save and index an uploaded document."""

        if not content:
            raise ValueError("Uploaded file is empty.")

        if len(content) > self.max_file_bytes:
            raise ValueError("Uploaded file exceeds the maximum allowed size.")

        safe_filename = original_filename.replace("\\", "/").split("/")[-1]

        if not safe_filename or safe_filename.startswith("."):
            raise ValueError("Invalid filename.")

        extension = Path(safe_filename).suffix.lower()

        if extension not in SUPPORTED_TYPES:
            raise ValueError(
                f"Unsupported file type: {extension}. Supported: {', '.join(SUPPORTED_TYPES)}"
            )

        document_id = uuid4().hex
        stored_path = self.upload_directory / f"{document_id}{extension}"

        stored_path.write_bytes(content)

        self.registry.create_document(
            document_id=document_id,
            filename=safe_filename,
            stored_path=str(stored_path),
            content_type=SUPPORTED_TYPES[extension],
        )

        try:
            document = parse_document(
                stored_path,
                document_id=document_id,
            )
            # Preserve the user's original filename for citations.
            document = replace(
                document,
                filename=safe_filename,
            )
            chunks = chunk_document(
                document,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )

            if not chunks:
                raise ValueError("Document produced no searchable chunks.")

            self.registry.save_chunks(chunks)
            self.indexer.index_chunks(chunks)

            self.registry.mark_ready(
                document_id=document_id,
                chunk_count=len(chunks),
            )

            result = self.registry.get_document(document_id)

            if result is None:
                raise RuntimeError("Document disappeared after indexing.")

            return result

        except Exception as exc:
            # Best-effort cleanup keeps failed documents out of retrieval.
            try:
                self.indexer.delete_document(document_id)
            finally:
                self.registry.delete_chunks(document_id)
                self.registry.mark_failed(document_id, str(exc))

            raise

    def rebuild_keyword_index(self) -> int:
        """Reconstruct BM25 from persistent, successfully indexed chunks."""

        chunks = self.registry.list_ready_chunks()
        self.indexer.bm25_index.add_chunks(chunks)

        return len(chunks)

    def delete_document(self, document_id: str) -> bool:
        """Delete a document from all storage systems."""

        document = self.registry.get_document(document_id)

        if document is None:
            return False

        self.indexer.delete_document(document_id)
        self.registry.delete_document(document_id)

        stored_path = Path(document["stored_path"])

        if stored_path.exists():
            stored_path.unlink()

        return True
