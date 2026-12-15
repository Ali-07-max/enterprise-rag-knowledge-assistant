"""Tests for BM25, RRF, and hybrid retrieval."""

from dataclasses import replace

import pytest
from qdrant_client import QdrantClient

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.indexing import KnowledgeIndexer
from enterprise_rag.retrieval.schemas import SearchHit
from enterprise_rag.storage.qdrant_store import QdrantVectorStore


def make_chunk(chunk_id: str, document_id: str, text: str):
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        filename=f"{document_id}.txt",
        chunk_index=0,
        page_number=1,
        text=text,
        start_char=0,
        end_char=len(text),
    )


def make_hit(chunk_id: str) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=chunk_id.split(":")[0],
        filename="test.txt",
        text="Test content",
        page_number=1,
        chunk_index=0,
        score=0.9,
    )


def test_bm25_retrieves_keyword_relevant_chunks():
    index = BM25Index()

    index.add_chunks(
        [
            make_chunk(
                "doc-1:0",
                "doc-1",
                "Annual leave entitlement for employees",
            ),
            make_chunk(
                "doc-2:0",
                "doc-2",
                "Customer database and financial records",
            ),
        ]
    )

    results = index.search("annual leave", limit=5)

    assert results
    assert results[0].document_id == "doc-1"
    assert results[0].bm25_score is not None

def test_bm25_returns_empty_for_unmatched_query():
    index = BM25Index()

    index.add_chunks([make_chunk("doc-1:0", "doc-1", "Annual leave policy")])

    assert index.search("quantum physics", limit=5) == []


def test_bm25_document_deletion():
    index = BM25Index()

    index.add_chunks(
        [
            make_chunk("doc-1:0", "doc-1", "Annual leave policy"),
            make_chunk("doc-2:0", "doc-2", "Annual leave entitlement"),
        ]
    )

    index.delete_document("doc-1")

    assert len(index) == 1
    results = index.search("annual leave")

    assert all(result.document_id != "doc-1" for result in results)


def test_rrf_prioritizes_results_found_by_both_retrievers():
    dense = [make_hit("doc-a:0"), make_hit("doc-b:0")]
    sparse = [make_hit("doc-b:0"), make_hit("doc-c:0")]

    results = reciprocal_rank_fusion(
        [dense, sparse],
        k=60,
        limit=3,
    )

    assert len(results) == 3
    assert results[0].chunk_id == "doc-b:0"
    assert results[0].score > results[1].score

def test_rrf_preserves_original_retrieval_scores():
    dense_hit = replace(
        make_hit("doc-1:0"),
        score=0.91,
        dense_score=0.91,
    )

    bm25_hit = replace(
        make_hit("doc-1:0"),
        score=4.75,
        bm25_score=4.75,
    )

    results = reciprocal_rank_fusion(
        [[dense_hit], [bm25_hit]],
        k=60,
        limit=5,
    )

    assert len(results) == 1

    result = results[0]

    assert result.dense_score == 0.91
    assert result.bm25_score == 4.75
    assert result.rrf_score is not None
    assert result.score == result.rrf_score

def test_rrf_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], k=0)

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], limit=0)


class FakeEmbedder:
    """Deterministic embedding provider for tests."""

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] if "leave" in text.lower() else [0.0, 1.0, 0.0] for text in texts]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


def test_end_to_end_hybrid_retrieval():
    client = QdrantClient(":memory:")

    vector_store = QdrantVectorStore(
        client=client,
        collection_name="hybrid_test",
        vector_size=3,
    )

    embedder = FakeEmbedder()
    bm25_index = BM25Index()

    indexer = KnowledgeIndexer(
        embedder,
        vector_store,
        bm25_index,
    )

    chunks = [
        make_chunk(
            "doc-1:0",
            "doc-1",
            "Employees receive annual leave entitlement.",
        ),
        make_chunk(
            "doc-2:0",
            "doc-2",
            "The customer database stores financial records.",
        ),
    ]

    indexer.index_chunks(chunks)

    retriever = HybridRetriever(
        embedder,
        vector_store,
        bm25_index,
    )

    results = retriever.search(
        "How much annual leave do employees receive?",
        dense_limit=5,
        sparse_limit=5,
        final_limit=5,
    )

    assert results
    assert results[0].document_id == "doc-1"
    # Verify retrieval signals survive the complete hybrid pipeline.
    assert results[0].dense_score is not None
    assert results[0].bm25_score is not None
    assert results[0].rrf_score is not None

    # Legacy score represents the fused ranking score.
    assert results[0].score == results[0].rrf_score
    indexer.delete_document("doc-1")

    results_after_deletion = retriever.search(
        "annual leave",
        final_limit=5,
    )

    assert all(result.document_id != "doc-1" for result in results_after_deletion)

    client.close()


def test_hybrid_retriever_rejects_empty_query():
    client = QdrantClient(":memory:")

    vector_store = QdrantVectorStore(
        client,
        "empty_query_test",
        3,
    )

    retriever = HybridRetriever(
        FakeEmbedder(),
        vector_store,
        BM25Index(),
    )

    with pytest.raises(ValueError, match="Query must not be empty"):
        retriever.search(" ")

    client.close()
