"""Compare retrieval quality and latency across RAG configurations."""

from collections import defaultdict
from dataclasses import dataclass
from time import perf_counter

from enterprise_rag.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.embeddings import FastEmbedder
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.retrieval.schemas import SearchHit
from enterprise_rag.storage.qdrant_store import QdrantVectorStore


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    case_id: str
    question: str
    relevant_chunk_ids: frozenset[str]


def run_retrieval_benchmark(
    cases: list[EvaluationCase],
    embedder: FastEmbedder,
    vector_store: QdrantVectorStore,
    bm25_index: BM25Index,
    reranker: CrossEncoderReranker,
    candidate_limit: int = 20,
    evaluation_k: int = 5,
) -> dict:
    """Evaluate retrieval relevance and execution latency."""

    if not cases:
        raise ValueError("Evaluation dataset cannot be empty.")

    if candidate_limit <= 0 or evaluation_k <= 0:
        raise ValueError("Evaluation limits must be greater than zero.")

    configurations = (
        "dense",
        "bm25",
        "hybrid_rrf",
        "hybrid_reranked",
    )

    metric_totals = {name: defaultdict(float) for name in configurations}

    latency_totals = defaultdict(float)
    stage_latency_totals = defaultdict(float)

    per_query = []

    for case in cases:
        if not case.question.strip() or not case.relevant_chunk_ids:
            raise ValueError(
                f"Evaluation case {case.case_id!r} needs a question "
                "and at least one relevant chunk ID."
            )

        # Dense retrieval: embedding generation + Qdrant search.
        started = perf_counter()

        query_vector = embedder.embed_query(case.question)

        dense_results = vector_store.search(
            query_vector,
            limit=candidate_limit,
        )

        dense_ms = (perf_counter() - started) * 1000

        # Keyword retrieval.
        started = perf_counter()

        sparse_results = bm25_index.search(
            case.question,
            limit=candidate_limit,
        )

        bm25_ms = (perf_counter() - started) * 1000

        # Reciprocal Rank Fusion.
        started = perf_counter()

        fused_results = reciprocal_rank_fusion(
            [dense_results, sparse_results],
            k=60,
            limit=candidate_limit,
        )

        fusion_ms = (perf_counter() - started) * 1000

        # Cross-encoder reranking.
        started = perf_counter()

        reranked_results = reranker.rerank(
            case.question,
            fused_results,
            top_k=candidate_limit,
        )

        reranking_ms = (perf_counter() - started) * 1000

        rankings: dict[str, list[SearchHit]] = {
            "dense": dense_results,
            "bm25": sparse_results,
            "hybrid_rrf": fused_results,
            "hybrid_reranked": reranked_results,
        }

        end_to_end_latency = {
            "dense": dense_ms,
            "bm25": bm25_ms,
            "hybrid_rrf": dense_ms + bm25_ms + fusion_ms,
            "hybrid_reranked": (dense_ms + bm25_ms + fusion_ms + reranking_ms),
        }

        stages = {
            "dense_embedding_and_search": dense_ms,
            "bm25_search": bm25_ms,
            "rrf_fusion": fusion_ms,
            "cross_encoder_reranking": reranking_ms,
        }

        for name, duration in stages.items():
            stage_latency_totals[name] += duration

        query_report = {
            "case_id": case.case_id,
            "question": case.question,
            "rankings": {},
        }

        relevant_ids = set(case.relevant_chunk_ids)

        for configuration, hits in rankings.items():
            retrieved_ids = [hit.chunk_id for hit in hits]

            metrics = {
                f"recall@{evaluation_k}": recall_at_k(
                    retrieved_ids,
                    relevant_ids,
                    evaluation_k,
                ),
                f"precision@{evaluation_k}": precision_at_k(
                    retrieved_ids,
                    relevant_ids,
                    evaluation_k,
                ),
                "mrr@10": reciprocal_rank(
                    retrieved_ids,
                    relevant_ids,
                    k=10,
                ),
                f"ndcg@{evaluation_k}": ndcg_at_k(
                    retrieved_ids,
                    relevant_ids,
                    evaluation_k,
                ),
            }

            for metric_name, value in metrics.items():
                metric_totals[configuration][metric_name] += value

            duration = end_to_end_latency[configuration]
            latency_totals[configuration] += duration

            query_report["rankings"][configuration] = {
                "chunk_ids": retrieved_ids[:candidate_limit],
                "metrics": metrics,
                "latency_ms": round(duration, 2),
            }

        per_query.append(query_report)

    summaries = {}

    for configuration in configurations:
        summaries[configuration] = {
            metric: round(total / len(cases), 4)
            for metric, total in metric_totals[configuration].items()
        }

        summaries[configuration]["latency_ms"] = round(
            latency_totals[configuration] / len(cases),
            2,
        )

    average_stages = {
        name: round(total / len(cases), 2) for name, total in stage_latency_totals.items()
    }

    return {
        "query_count": len(cases),
        "candidate_limit": candidate_limit,
        "evaluation_k": evaluation_k,
        "summary": summaries,
        "average_stage_latency_ms": average_stages,
        "per_query": per_query,
    }
