"""Coordinate document embedding and retrieval indexing."""

from collections.abc import Sequence

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.retrieval.bm25 import BM25Index
from enterprise_rag.retrieval.embeddings import FastEmbedder
from enterprise_rag.storage.qdrant_store import QdrantVectorStore


class KnowledgeIndexer:
    """Index chunks in dense and BM25 retrieval systems using bounded batches."""

    def __init__(
        self,
        embedder: FastEmbedder,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index,
        batch_size: int = 4,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be greater than zero.")

        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.batch_size = batch_size

    def index_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Embed and upsert chunks in small batches."""

        if not chunks:
            return

        # Process only a small number of chunks at a time.
        for start in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[start : start + self.batch_size]
            texts = [chunk.text for chunk in batch_chunks]

            vectors = self.embedder.embed_documents(texts)

            if len(vectors) != len(batch_chunks):
                raise ValueError(
                    "Embedding model returned an unexpected vector count."
                )

            self.vector_store.upsert_chunks(batch_chunks, vectors)

            # Release temporary embedding data before processing the next batch.
            del vectors, texts, batch_chunks

        # Update BM25 only after every dense batch has been stored successfully.
        self.bm25_index.add_chunks(chunks)

    def delete_document(self, document_id: str) -> None:
        """Delete a document from both retrieval indexes."""

        self.vector_store.delete_document(document_id)
        self.bm25_index.delete_document(document_id)
