"""Application dependency construction and lifecycle resources."""

from dataclasses import dataclass

from qdrant_client import QdrantClient

from enterprise_rag.conversation.orchestrator import ConversationOrchestrator
from enterprise_rag.core.config import Settings
from enterprise_rag.ingestion.service import DocumentIngestionService
from enterprise_rag.llm.base import LLMProvider
from enterprise_rag.llm.factory import create_llm_provider
from enterprise_rag.llm.service import RAGChatService
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.embeddings import FastEmbedder
from enterprise_rag.retrieval.hybrid import HybridRetriever
from enterprise_rag.retrieval.indexing import KnowledgeIndexer
from enterprise_rag.retrieval.reranker import CrossEncoderReranker
from enterprise_rag.storage.qdrant_store import QdrantVectorStore
from enterprise_rag.storage.registry import DocumentRegistry
from enterprise_rag.storage.registry_factory import create_registry


@dataclass(slots=True)
class RuntimeServices:
    """Resources shared by the application's API routes."""

    settings: Settings
    registry: DocumentRegistry
    qdrant_client: QdrantClient
    ingestion: DocumentIngestionService
    retriever: HybridRetriever
    chat: ConversationOrchestrator
    llm: LLMProvider

    def close(self) -> None:
        """Release external resources."""

        self.qdrant_client.close()
        self.llm.close()


def build_runtime(settings: Settings) -> RuntimeServices:
    """Initialize databases, models, indexes, and application services."""

    registry = create_registry(settings)
    registry.initialize()

    qdrant_api_key = settings.qdrant_api_key.get_secret_value().strip()

    if "cloud.qdrant.io" in settings.qdrant_url and not qdrant_api_key:
        raise ValueError("QDRANT_API_KEY is required when using Qdrant Cloud.")

    qdrant_client = QdrantClient(
        url=settings.qdrant_url,
        api_key=qdrant_api_key or None,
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

    llm = create_llm_provider(settings)

    knowledge_service = RAGChatService(
        retriever=retriever,
        llm=llm,
        candidate_limit=settings.candidate_limit,
        final_limit=settings.final_context_limit,
        min_rerank_score=settings.min_rerank_score,
    )

    chat = ConversationOrchestrator(
        knowledge_service=knowledge_service,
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
