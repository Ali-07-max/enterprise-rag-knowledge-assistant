"""Shared retrieval result structures."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A retrieved chunk with retrieval and reranking scores."""

    chunk_id: str
    document_id: str
    filename: str
    text: str
    page_number: int | None
    chunk_index: int
    score: float
    rerank_score: float | None = None
