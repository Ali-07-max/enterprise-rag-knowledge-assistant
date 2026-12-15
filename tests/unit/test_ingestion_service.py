"""Tests for complete document ingestion orchestration."""

from qdrant_client import QdrantClient

from enterprise_rag.ingestion.service import DocumentIngestionService
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.indexing import KnowledgeIndexer
from enterprise_rag.storage.qdrant_store import QdrantVectorStore
from enterprise_rag.storage.sqlite_registry import SQLiteRegistry


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


def build_service(tmp_path):
    registry = SQLiteRegistry(tmp_path / "metadata.sqlite3")
    registry.initialize()

    client = QdrantClient(":memory:")

    vector_store = QdrantVectorStore(
        client,
        "ingestion_test",
        vector_size=3,
    )

    bm25_index = BM25Index()

    indexer = KnowledgeIndexer(
        FakeEmbedder(),
        vector_store,
        bm25_index,
    )

    service = DocumentIngestionService(
        registry,
        indexer,
        tmp_path / "uploads",
        chunk_size=100,
        chunk_overlap=15,
    )

    return service, registry, indexer, client


def test_ingestion_indexes_and_persists_document(tmp_path):
    service, registry, indexer, client = build_service(tmp_path)

    try:
        content = (
            b"Employees receive annual leave according to company policy. "
            b"Leave requests must be submitted through the HR portal. "
            b"Managers approve leave requests."
        )

        document = service.ingest_bytes(content, "handbook.txt")

        assert document["status"] == "ready"
        assert document["chunk_count"] > 0

        assert registry.list_ready_chunks()
        assert indexer.bm25_index.search("annual leave")

        restored_index = BM25Index()
        restored_index.add_chunks(registry.list_ready_chunks())

        assert restored_index.search("annual leave")

    finally:
        client.close()


def test_ingestion_rejects_unsupported_file(tmp_path):
    service, _, _, client = build_service(tmp_path)

    try:
        import pytest

        with pytest.raises(ValueError, match="Unsupported file type"):
            service.ingest_bytes(b"some content", "document.csv")
    finally:
        client.close()


def test_ingestion_rejects_oversized_file(tmp_path):
    service, _, _, client = build_service(tmp_path)

    service.max_file_bytes = 10

    try:
        import pytest

        with pytest.raises(ValueError, match="maximum allowed size"):
            service.ingest_bytes(b"x" * 20, "document.txt")
    finally:
        client.close()


def test_document_deletion_removes_all_representations(tmp_path):
    service, registry, indexer, client = build_service(tmp_path)

    try:
        document = service.ingest_bytes(
            b"Employees receive annual leave.",
            "handbook.txt",
        )

        document_id = document["id"]

        assert service.delete_document(document_id) is True
        assert registry.get_document(document_id) is None
        assert len(indexer.bm25_index) == 0

        assert service.delete_document(document_id) is False

    finally:
        client.close()

class FailingSecondBatchEmbedder:
    """Simulate an embedding failure after the first batch succeeds."""

    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1

        if self.calls == 2:
            raise RuntimeError("Simulated second-batch embedding failure.")

        return [[1.0, 0.0, 0.0] for _ in texts]


def test_ingestion_cleans_up_partial_index_when_batch_fails(tmp_path):
    import pytest

    service, registry, indexer, client = build_service(tmp_path)

    embedder = FailingSecondBatchEmbedder()
    indexer.embedder = embedder

    try:
        content = (
            "Employees receive annual leave according to company policy. " * 20
        ).encode()

        with pytest.raises(
            RuntimeError,
            match="Simulated second-batch embedding failure",
        ):
            service.ingest_bytes(content, "large_handbook.txt")

        # The first batch succeeded; the second batch failed.
        assert embedder.calls == 2

        # The document should remain registered as failed, not ready.
        documents = registry.list_documents()

        assert len(documents) == 1
        failed_document = documents[0]

        assert failed_document["status"] == "failed"

        # Previously uploaded Qdrant vectors must be deleted.
        stored_points = client.count(
            collection_name="ingestion_test",
            exact=True,
        )
        assert stored_points.count == 0

        # No partially indexed chunks should remain in BM25.
        assert len(indexer.bm25_index) == 0

    finally:
        client.close()