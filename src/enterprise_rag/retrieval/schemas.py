"""Shared retrieval result structures."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SearchHit:
    """A retrieved chunk with scores from each retrieval stage."""

    chunk_id: str
    document_id: str
    filename: str
    text: str
    page_number: int | None
    chunk_index: int

    # Backward-compatible score representing the current retrieval stage.
    score: float

    # Original scores preserved independently.
    rerank_score: float | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None