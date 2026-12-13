"""Tests for persistent document metadata."""

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.storage.sqlite_registry import SQLiteRegistry


def test_document_and_chunk_persistence(tmp_path):
    database = tmp_path / "metadata.sqlite3"
    registry = SQLiteRegistry(database)

    registry.initialize()

    registry.create_document(
        document_id="doc-1",
        filename="handbook.txt",
        stored_path="/tmp/handbook.txt",
        content_type="text/plain",
    )

    chunk = DocumentChunk(
        chunk_id="doc-1:0",
        document_id="doc-1",
        filename="handbook.txt",
        chunk_index=0,
        page_number=None,
        text="Annual leave policy.",
        start_char=0,
        end_char=21,
    )

    registry.save_chunks([chunk])
    registry.mark_ready("doc-1", 1)

    # New registry instance simulates application restart.
    restarted_registry = SQLiteRegistry(database)

    document = restarted_registry.get_document("doc-1")
    chunks = restarted_registry.list_ready_chunks()

    assert document is not None
    assert document["status"] == "ready"
    assert document["chunk_count"] == 1
    assert len(chunks) == 1
    assert chunks[0].text == "Annual leave policy."


def test_failed_documents_are_excluded_from_ready_chunks(tmp_path):
    registry = SQLiteRegistry(tmp_path / "metadata.sqlite3")
    registry.initialize()

    registry.create_document(
        "doc-2",
        "broken.txt",
        "/tmp/broken.txt",
        "text/plain",
    )

    registry.mark_failed("doc-2", "Parser failure")

    assert registry.list_ready_chunks() == []
    assert registry.get_document("doc-2")["status"] == "failed"


def test_delete_document_cascades_to_chunks(tmp_path):
    registry = SQLiteRegistry(tmp_path / "metadata.sqlite3")
    registry.initialize()

    registry.create_document(
        "doc-3",
        "test.txt",
        "/tmp/test.txt",
        "text/plain",
    )

    registry.save_chunks(
        [
            DocumentChunk(
                chunk_id="doc-3:0",
                document_id="doc-3",
                filename="test.txt",
                chunk_index=0,
                page_number=None,
                text="Test text",
                start_char=0,
                end_char=9,
            )
        ]
    )

    registry.delete_document("doc-3")

    assert registry.get_document("doc-3") is None
    assert registry.list_ready_chunks() == []
