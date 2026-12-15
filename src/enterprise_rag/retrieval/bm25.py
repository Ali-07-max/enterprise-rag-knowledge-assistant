"""Keyword-based retrieval using BM25."""

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.retrieval.schemas import SearchHit


def tokenize(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens."""

    return re.findall(r"\b[a-z0-9]+\b", text.lower())


class BM25Index:
    """An in-memory BM25 index over document chunks."""

    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}
        self._tokenized_chunks: list[list[str]] = []
        self._indexed_chunks: list[DocumentChunk] = []
        self._index: BM25Okapi | None = None

    def _rebuild(self) -> None:
        """Rebuild the index after corpus changes."""

        indexed = [(chunk, tokenize(chunk.text)) for chunk in self._chunks.values()]

        indexed = [(chunk, tokens) for chunk, tokens in indexed if tokens]

        self._indexed_chunks = [item[0] for item in indexed]
        self._tokenized_chunks = [item[1] for item in indexed]

        self._index = BM25Okapi(self._tokenized_chunks) if self._tokenized_chunks else None

    def add_chunks(self, chunks: Sequence[DocumentChunk]) -> None:
        """Add or update chunks in the index."""

        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk

        self._rebuild()

    def delete_document(self, document_id: str) -> None:
        """Remove all chunks belonging to a document."""

        self._chunks = {
            chunk_id: chunk
            for chunk_id, chunk in self._chunks.items()
            if chunk.document_id != document_id
        }

        self._rebuild()

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[SearchHit]:
        """Retrieve keyword-relevant chunks using BM25."""

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        query_tokens = tokenize(query)

        if not query_tokens or self._index is None:
            return []

        scores = self._index.get_scores(query_tokens)

        # Exclude documents without any matching query terms.
        candidates = [
            (index, float(score))
            for index, score in enumerate(scores)
            if any(token in self._tokenized_chunks[index] for token in query_tokens)
        ]

        candidates.sort(key=lambda item: item[1], reverse=True)

        return [
            SearchHit(
                chunk_id=self._indexed_chunks[index].chunk_id,
                document_id=self._indexed_chunks[index].document_id,
                filename=self._indexed_chunks[index].filename,
                text=self._indexed_chunks[index].text,
                page_number=self._indexed_chunks[index].page_number,
                chunk_index=self._indexed_chunks[index].chunk_index,
                score=score,
                bm25_score=score,
            )
            for index, score in candidates[:limit]
        ]

    def __len__(self) -> int:
        return len(self._indexed_chunks)
