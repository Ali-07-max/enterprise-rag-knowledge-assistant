"""Tests for cross-encoder reranking."""

from collections.abc import Iterable

import pytest

from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.retrieval.schemas import SearchHit


def make_hit(chunk_id: str, text: str, score: float) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=chunk_id.split(":")[0],
        filename="handbook.pdf",
        text=text,
        page_number=2,
        chunk_index=0,
        score=score,
    )


class FakeCrossEncoder:
    """Deterministic cross-encoder for testing."""

    def rerank(
        self,
        query: str,
        documents: Iterable[str],
        batch_size: int = 64,
    ) -> Iterable[float]:
        return iter(0.9 if "leave" in text.lower() else 0.2 for text in documents)


def test_reranker_reorders_by_relevance():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    hits = [
        make_hit("doc-1:0", "Customer financial records", 0.03),
        make_hit("doc-2:0", "Annual leave entitlement", 0.02),
    ]

    results = reranker.rerank(
        query="How much annual leave is provided?",
        hits=hits,
        top_k=2,
    )

    assert results[0].chunk_id == "doc-2:0"
    assert results[0].rerank_score == 0.9
    assert results[0].score == 0.02


def test_reranker_applies_top_k():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    hits = [
        make_hit("doc-1:0", "Annual leave policy", 0.03),
        make_hit("doc-2:0", "Financial records", 0.02),
    ]

    results = reranker.rerank(
        "Annual leave",
        hits,
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].chunk_id == "doc-1:0"


def test_reranker_handles_empty_results():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    assert reranker.rerank("Annual leave", []) == []


def test_reranker_rejects_empty_query():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    with pytest.raises(ValueError, match="Query must not be empty"):
        reranker.rerank("", [make_hit("doc-1:0", "Test", 0.1)])


def test_reranker_rejects_invalid_top_k():
    reranker = CrossEncoderReranker(model=FakeCrossEncoder())

    with pytest.raises(ValueError):
        reranker.rerank("Test", [], top_k=0)


def test_reranker_rejects_invalid_batch_size():
    with pytest.raises(ValueError):
        CrossEncoderReranker(model=FakeCrossEncoder(), batch_size=0)


def test_reranker_rejects_missing_scores():
    class BrokenModel:
        def rerank(self, query, documents, batch_size=64):
            return iter([0.5])

    reranker = CrossEncoderReranker(model=BrokenModel())

    hits = [
        make_hit("doc-1:0", "First passage", 0.03),
        make_hit("doc-2:0", "Second passage", 0.02),
    ]

    with pytest.raises(RuntimeError, match="different number of scores"):
        reranker.rerank("Test query", hits)


def test_hybrid_retriever_uses_reranker():
    class FakeEmbedder:
        def embed_query(self, query):
            return [1.0, 0.0, 0.0]

    class FakeVectorStore:
        def search(self, query_vector, limit):
            return [
                make_hit("doc-1:0", "Customer financial records", 0.9),
                make_hit("doc-2:0", "Annual leave policy", 0.8),
            ]

    class FakeBM25Index:
        def search(self, query, limit):
            return [
                make_hit("doc-2:0", "Annual leave policy", 5.0),
            ]

    retriever = HybridRetriever(
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(),
        bm25_index=FakeBM25Index(),
        reranker=CrossEncoderReranker(model=FakeCrossEncoder()),
    )

    results = retriever.search(
        query="How much annual leave?",
        candidate_limit=5,
        final_limit=1,
    )

    assert len(results) == 1
    assert results[0].document_id == "doc-2"
    assert results[0].rerank_score == 0.9
