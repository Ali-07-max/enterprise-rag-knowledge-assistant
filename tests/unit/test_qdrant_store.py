"""Tests for Qdrant vector storage."""

import pytest
from qdrant_client import QdrantClient

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.storage.qdrant_store import QdrantVectorStore


@pytest.fixture
def vector_store():
    client = QdrantClient(":memory:")

    store = QdrantVectorStore(
        client=client,
        collection_name="test_knowledge",
        vector_size=3,
    )

    yield store

    client.close()


def make_chunk(
    chunk_id: str,
    document_id: str,
    text: str,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        filename="handbook.pdf",
        chunk_index=0,
        page_number=3,
        text=text,
        start_char=0,
        end_char=len(text),
    )


def test_upsert_and_semantic_search(vector_store):
    chunks = [
        make_chunk(
            "doc-1:0",
            "doc-1",
            "Employees receive annual leave.",
        ),
        make_chunk(
            "doc-2:0",
            "doc-2",
            "The database stores customer records.",
        ),
    ]

    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    vector_store.upsert_chunks(chunks, vectors)

    results = vector_store.search([1.0, 0.0, 0.0], limit=2)

    assert len(results) == 2
    assert results[0].chunk_id == "doc-1:0"
    assert results[0].document_id == "doc-1"
    assert results[0].filename == "handbook.pdf"
    assert results[0].page_number == 3
    assert results[0].score > results[1].score


def test_reject_mismatched_chunk_and_vector_counts(vector_store):
    chunk = make_chunk("doc-1:0", "doc-1", "Some content")

    with pytest.raises(ValueError, match="exactly one embedding"):
        vector_store.upsert_chunks([chunk], [])


def test_reject_wrong_vector_dimension(vector_store):
    chunk = make_chunk("doc-1:0", "doc-1", "Some content")

    with pytest.raises(ValueError, match="dimensions"):
        vector_store.upsert_chunks([chunk], [[0.1, 0.2]])


def test_delete_document(vector_store):
    chunks = [
        make_chunk("doc-1:0", "doc-1", "Annual leave"),
        make_chunk("doc-2:0", "doc-2", "Customer records"),
    ]

    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    vector_store.upsert_chunks(chunks, vectors)
    vector_store.delete_document("doc-1")

    results = vector_store.search([1.0, 0.0, 0.0], limit=5)

    assert len(results) == 1
    assert results[0].document_id == "doc-2"
