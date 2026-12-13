"""Combine dense retrieval, BM25, RRF, and optional reranking."""

from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.embeddings import FastEmbedder
from enterprise_rag.retrieval.fusion import reciprocal_rank_fusion
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.retrieval.schemas import SearchHit
from enterprise_rag.storage.qdrant_store import QdrantVectorStore


class HybridRetriever:
    """Execute hybrid retrieval followed by optional cross-encoder reranking."""

    def __init__(
        self,
        embedder: FastEmbedder,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index,
        rrf_k: int = 60,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.rrf_k = rrf_k
        self.reranker = reranker

    def search(
        self,
        query: str,
        dense_limit: int = 20,
        sparse_limit: int = 20,
        candidate_limit: int = 20,
        final_limit: int = 5,
    ) -> list[SearchHit]:
        """Retrieve, fuse, and optionally rerank document chunks."""

        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        if min(dense_limit, sparse_limit, candidate_limit, final_limit) <= 0:
            raise ValueError("Retrieval limits must be greater than zero.")

        query_vector = self.embedder.embed_query(query)

        dense_results = self.vector_store.search(
            query_vector=query_vector,
            limit=dense_limit,
        )

        sparse_results = self.bm25_index.search(
            query=query,
            limit=sparse_limit,
        )

        fused_results = reciprocal_rank_fusion(
            [dense_results, sparse_results],
            k=self.rrf_k,
            limit=candidate_limit,
        )

        if self.reranker is not None:
            return self.reranker.rerank(
                query=query,
                hits=fused_results,
                top_k=final_limit,
            )

        return fused_results[:final_limit]
