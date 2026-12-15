"""Tests for memory-bounded document indexing."""

import pytest

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.retrieval.indexing import KnowledgeIndexer


def make_chunks(count: int) -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id=f"doc-1:{i}",
            document_id="doc-1",
            filename="test.txt",
            chunk_index=i,
            page_number=1,
            text=f"Test document chunk number {i}",
            start_char=i * 30,
            end_char=(i + 1) * 30,
        )
        for i in range(count)
    ]


class RecordingEmbedder:
    def __init__(self):
        self.batch_sizes = []

    def embed_documents(self, texts):
        self.batch_sizes.append(len(texts))
        return [[1.0, 0.0, 0.0] for _ in texts]


class RecordingVectorStore:
    def __init__(self):
        self.batch_sizes = []
        self.uploaded_chunk_ids = []

    def upsert_chunks(self, chunks, vectors):
        self.batch_sizes.append(len(chunks))
        self.uploaded_chunk_ids.extend(chunk.chunk_id for chunk in chunks)


class RecordingBM25:
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.added_chunks = []

    def add_chunks(self, chunks):
        # BM25 must only update after all dense batches succeed.
        assert len(self.vector_store.batch_sizes) == 3
        self.added_chunks.extend(chunks)


def test_indexer_processes_chunks_in_bounded_batches():
    embedder = RecordingEmbedder()
    vector_store = RecordingVectorStore()
    bm25 = RecordingBM25(vector_store)

    indexer = KnowledgeIndexer(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25,
        batch_size=4,
    )

    chunks = make_chunks(9)
    indexer.index_chunks(chunks)

    assert embedder.batch_sizes == [4, 4, 1]
    assert vector_store.batch_sizes == [4, 4, 1]

    assert vector_store.uploaded_chunk_ids == [
        chunk.chunk_id for chunk in chunks
    ]

    assert bm25.added_chunks == chunks


def test_indexer_rejects_zero_batch_size():
    with pytest.raises(ValueError, match="greater than zero"):
        KnowledgeIndexer(
            embedder=RecordingEmbedder(),
            vector_store=RecordingVectorStore(),
            bm25_index=RecordingBM25(RecordingVectorStore()),
            batch_size=0,
        )
