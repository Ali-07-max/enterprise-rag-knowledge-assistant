"""Request and response models for question answering."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)


class CitationResponse(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None
    excerpt: str
    rerank_score: float | None


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    abstained: bool
