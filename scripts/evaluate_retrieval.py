"""Run the retrieval benchmark against the local knowledge base."""

import argparse
import json
from pathlib import Path

from qdrant_client import QdrantClient

from enterprise_rag.core.config import Settings
from enterprise_rag.evaluation.benchmark import (
    EvaluationCase,
    run_retrieval_benchmark,
)
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.embeddings import FastEmbedder
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.storage.qdrant_store import QdrantVectorStore
from enterprise_rag.storage.sqlite_registry import SQLiteRegistry


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Enterprise RAG retrieval quality.")

    parser.add_argument(
        "--dataset",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation_report.json"),
    )

    args = parser.parse_args()

    raw_cases = json.loads(args.dataset.read_text(encoding="utf-8"))

    cases = [
        EvaluationCase(
            case_id=item["case_id"],
            question=item["question"],
            relevant_chunk_ids=frozenset(item["relevant_chunk_ids"]),
        )
        for item in raw_cases
    ]

    settings = Settings()

    registry = SQLiteRegistry(settings.sqlite_path)
    chunks = registry.list_ready_chunks()

    if not chunks:
        raise RuntimeError("No indexed document chunks found. Upload documents first.")

    client = QdrantClient(
        url=settings.qdrant_url,
        timeout=settings.qdrant_timeout,
    )

    try:
        vector_store = QdrantVectorStore(
            client,
            settings.qdrant_collection,
            settings.embedding_dimensions,
        )

        vector_store.ensure_collection()

        bm25_index = BM25Index()
        bm25_index.add_chunks(chunks)

        embedder = FastEmbedder(settings.embedding_model)

        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            threads=settings.reranker_threads,
        )

        report = run_retrieval_benchmark(
            cases=cases,
            embedder=embedder,
            vector_store=vector_store,
            bm25_index=bm25_index,
            reranker=reranker,
            candidate_limit=settings.candidate_limit,
            evaluation_k=settings.final_context_limit,
        )

        report["corpus_chunk_count"] = len(chunks)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print(json.dumps(report["summary"], indent=2))
        print(f"\nReport saved to: {args.output}")

    finally:
        client.close()


if __name__ == "__main__":
    main()
