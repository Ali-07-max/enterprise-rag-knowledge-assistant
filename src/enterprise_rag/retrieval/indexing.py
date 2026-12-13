"""Coordinate document embedding and retrieval indexing."""

from collections.abc import Sequence

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.embeddings import FastEmbedder
from enterprise_rag.storage.qdrant_store import QdrantVectorStore


class KnowledgeIndexer:
    """Index chunks in both the dense and BM25 retrieval systems."""

    def __init__(
        self,
        embedder: FastEmbedder,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Generate vectors and index chunks in both search systems."""

        if not chunks:
            return

        texts = [chunk.text for chunk in chunks]
        vectors = self.embedder.embed_documents(texts)

        if len(vectors) != len(chunks):
            raise ValueError("Embedding model returned an unexpected vector count.")

        self.vector_store.upsert_chunks(chunks, vectors)
        self.bm25_index.add_chunks(chunks)

    def delete_document(self, document_id: str) -> None:
        """Delete a document from both retrieval indexes."""

        self.vector_store.delete_document(document_id)
        self.bm25_index.delete_document(document_id)
