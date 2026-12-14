"""Integration tests for the PostgreSQL document registry."""

import os
from collections.abc import Iterator

import psycopg
import pytest

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.storage.postgres_registry import PostgresRegistry


@pytest.fixture
def registry() -> Iterator[PostgresRegistry]:
    """Provide an isolated PostgreSQL registry for each test."""

    connection_string = os.getenv("TEST_POSTGRES_DSN")

    if not connection_string:
        pytest.skip("TEST_POSTGRES_DSN is not configured.")

    def reset_tables() -> None:
        with psycopg.connect(connection_string) as connection:
            connection.execute("DROP TABLE IF EXISTS chunks CASCADE")
            connection.execute("DROP TABLE IF EXISTS documents CASCADE")

    reset_tables()

    postgres_registry = PostgresRegistry(connection_string)
    postgres_registry.initialize()

    yield postgres_registry

    reset_tables()


def create_test_chunk() -> DocumentChunk:
    """Create a representative document chunk."""

    return DocumentChunk(
        chunk_id="doc-1:0",
        document_id="doc-1",
        filename="handbook.txt",
        chunk_index=0,
        page_number=None,
        text="Annual leave policy.",
        start_char=0,
        end_char=21,
    )


def test_document_and_chunk_persistence(registry: PostgresRegistry) -> None:
    """Verify document and chunk persistence across registry instances."""

    registry.create_document(
        document_id="doc-1",
        filename="handbook.txt",
        stored_path="/tmp/handbook.txt",
        content_type="text/plain",
    )

    registry.save_chunks([create_test_chunk()])
    registry.mark_ready("doc-1", 1)

    restarted_registry = PostgresRegistry(registry.connection_string)

    document = restarted_registry.get_document("doc-1")
    chunks = restarted_registry.list_ready_chunks()

    assert document is not None
    assert document["status"] == "ready"
    assert document["chunk_count"] == 1
    assert len(chunks) == 1
    assert chunks[0].text == "Annual leave policy."


def test_failed_documents_are_excluded_from_ready_chunks(
    registry: PostgresRegistry,
) -> None:
    """Verify failed documents cannot appear in ready chunks."""

    registry.create_document(
        "doc-2",
        "broken.txt",
        "/tmp/broken.txt",
        "text/plain",
    )

    registry.save_chunks(
        [
            DocumentChunk(
                chunk_id="doc-2:0",
                document_id="doc-2",
                filename="broken.txt",
                chunk_index=0,
                page_number=None,
                text="Unprocessed content.",
                start_char=0,
                end_char=21,
            )
        ]
    )

    registry.mark_failed("doc-2", "Parser failure")

    assert registry.list_ready_chunks() == []

    document = registry.get_document("doc-2")

    assert document is not None
    assert document["status"] == "failed"


def test_delete_document_cascades_to_chunks(
    registry: PostgresRegistry,
) -> None:
    """Verify document deletion removes associated chunks."""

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

    with psycopg.connect(registry.connection_string) as connection:
        result = connection.execute(
            "SELECT COUNT(*) AS total FROM chunks WHERE document_id = %s",
            ("doc-3",),
        ).fetchone()

    assert result[0] == 0


def test_failed_transaction_rolls_back(
    registry: PostgresRegistry,
) -> None:
    """Verify a failed database operation does not damage existing data."""

    registry.create_document(
        "doc-4",
        "original.txt",
        "/tmp/original.txt",
        "text/plain",
    )

    with pytest.raises(psycopg.errors.UniqueViolation):
        registry.create_document(
            "doc-4",
            "duplicate.txt",
            "/tmp/duplicate.txt",
            "text/plain",
        )

    document = registry.get_document("doc-4")

    assert document is not None
    assert document["filename"] == "original.txt"