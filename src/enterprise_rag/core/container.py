"""Application dependency construction and lifecycle resources."""

from dataclasses import dataclass

from qdrant_client import QdrantClient

from enterprise_rag.core.config import Settings
from enterprise_rag.ingestion.service import DocumentIngestionService
from enterprise_rag.llm.client import OpenAICompatibleLLM
from enterprise_rag.llm.service import RAGChatService
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.embeddings import FastEmbedder
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.indexing import KnowledgeIndexer
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.storage.qdrant_store import QdrantVectorStore
from enterprise_rag.storage.sqlite_registry import SQLiteRegistry


@dataclass(slots=True)
class RuntimeServices:
    """Resources shared by the application's API routes."""

    settings: Settings
    registry: SQLiteRegistry
    qdrant_client: QdrantClient
    ingestion: DocumentIngestionService
    retriever: HybridRetriever
    chat: RAGChatService
    llm: OpenAICompatibleLLM

    def close(self) -> None:
        """Release external resources."""

        self.qdrant_client.close()
        self.llm.close()


def build_runtime(settings: Settings) -> RuntimeServices:
    """Initialize databases, models, indexes, and application services."""

    registry = SQLiteRegistry(settings.sqlite_path)
    registry.initialize()

    qdrant_client = QdrantClient(
        url=settings.qdrant_url,
        timeout=settings.qdrant_timeout,
    )

    # Fail during startup rather than waiting for the first user request.
    qdrant_client.get_collections()

    embedder = FastEmbedder(
        model_name=settings.embedding_model,
    )

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=settings.qdrant_collection,
        vector_size=settings.embedding_dimensions,
    )

    bm25_index = BM25Index()

    indexer = KnowledgeIndexer(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
    )

    ingestion = DocumentIngestionService(
        registry=registry,
        indexer=indexer,
        upload_directory=settings.upload_directory,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        max_file_bytes=settings.max_file_bytes,
    )

    restored_chunks = ingestion.rebuild_keyword_index()

    print(f"Restored {restored_chunks} searchable chunks into BM25.")

    reranker = None

    if settings.enable_reranker:
        reranker = CrossEncoderReranker(
            model_name=settings.reranker_model,
            threads=settings.reranker_threads,
        )

    retriever = HybridRetriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
        reranker=reranker,
    )

    if settings.llm_provider == "gemini":
        gemini_api_key = settings.gemini_api_key.get_secret_value().strip()

        if not gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be configured when LLM_PROVIDER=gemini.")

        llm = OpenAICompatibleLLM(
            base_url=settings.gemini_base_url,
            api_key=gemini_api_key,
            model=settings.gemini_model,
            timeout=settings.llm_timeout_seconds,
            reasoning_effort=settings.gemini_reasoning_effort,
        )
    else:
        llm = OpenAICompatibleLLM(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout=settings.llm_timeout_seconds,
            extra_body={"reasoning_effort": "none"},
        )

    chat = RAGChatService(
        retriever=retriever,
        llm=llm,
        candidate_limit=settings.candidate_limit,
        final_limit=settings.final_context_limit,
        min_rerank_score=settings.min_rerank_score,
    )

    return RuntimeServices(
        settings=settings,
        registry=registry,
        qdrant_client=qdrant_client,
        ingestion=ingestion,
        retriever=retriever,
        chat=chat,
        llm=llm,
    )
