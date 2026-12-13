"""Tests for the retrieval benchmark runner."""

import pytest

from enterprise_rag.evaluation.benchmark import (
    EvaluationCase,
    run_retrieval_benchmark,
)
from enterprise_rag.retrieval.schemas import SearchHit


def make_hit(chunk_id: str, text: str) -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        document_id=chunk_id.split(":")[0],
        filename="test.pdf",
        text=text,
        page_number=1,
        chunk_index=0,
        score=0.5,
    )


class FakeEmbedder:
    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


class FakeVectorStore:
    def search(self, query_vector, limit):
        return [
            make_hit("doc-1:0", "Annual leave policy"),
            make_hit("doc-2:0", "Financial records"),
        ][:limit]


class FakeBM25:
    def search(self, query, limit):
        return [
            make_hit("doc-2:0", "Financial records"),
            make_hit("doc-1:0", "Annual leave policy"),
        ][:limit]


class FakeReranker:
    def rerank(self, query, hits, top_k):
        reordered = sorted(
            hits,
            key=lambda hit: hit.chunk_id == "doc-1:0",
            reverse=True,
        )
        return reordered[:top_k]


def test_benchmark_compares_all_four_configurations():
    cases = [
        EvaluationCase(
            case_id="leave-question",
            question="How many annual leave days?",
            relevant_chunk_ids=frozenset({"doc-1:0"}),
        )
    ]

    report = run_retrieval_benchmark(
        cases=cases,
        embedder=FakeEmbedder(),
        vector_store=FakeVectorStore(),
        bm25_index=FakeBM25(),
        reranker=FakeReranker(),
        candidate_limit=5,
        evaluation_k=2,
    )

    assert report["query_count"] == 1

    assert set(report["summary"]) == {
        "dense",
        "bm25",
        "hybrid_rrf",
        "hybrid_reranked",
    }

    assert report["summary"]["hybrid_reranked"]["recall@2"] == 1.0

    assert report["per_query"][0]["rankings"]["hybrid_reranked"]["chunk_ids"][0] == "doc-1:0"
    assert report["summary"]["hybrid_reranked"]["latency_ms"] >= 0

    assert set(report["average_stage_latency_ms"]) == {
        "dense_embedding_and_search",
        "bm25_search",
        "rrf_fusion",
        "cross_encoder_reranking",
    }


def test_benchmark_rejects_empty_dataset():
    with pytest.raises(ValueError, match="cannot be empty"):
        run_retrieval_benchmark(
            [],
            FakeEmbedder(),
            FakeVectorStore(),
            FakeBM25(),
            FakeReranker(),
        )


def test_benchmark_rejects_missing_ground_truth():
    cases = [
        EvaluationCase(
            case_id="invalid",
            question="What is the policy?",
            relevant_chunk_ids=frozenset(),
        )
    ]

    with pytest.raises(ValueError, match="relevant chunk ID"):
        run_retrieval_benchmark(
            cases,
            FakeEmbedder(),
            FakeVectorStore(),
            FakeBM25(),
            FakeReranker(),
        )
