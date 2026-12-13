"""Question-answering API routes."""

import logging

from fastapi import APIRouter, HTTPException, Request

from enterprise_rag.api.schemas.chat import (
    ChatRequest,
    ChatResponse,
    CitationResponse,
)

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse)
def ask_question(payload: ChatRequest, request: Request) -> ChatResponse:
    """Answer a question using retrieved organizational knowledge."""

    try:
        result = request.app.state.services.chat.ask(payload.question)

        return ChatResponse(
            answer=result.answer,
            abstained=result.abstained,
            citations=[
                CitationResponse(
                    source_id=citation.source_id,
                    chunk_id=citation.chunk_id,
                    document_id=citation.document_id,
                    filename=citation.filename,
                    page_number=citation.page_number,
                    excerpt=citation.excerpt,
                    rerank_score=citation.rerank_score,
                )
                for citation in result.citations
            ],
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Question answering failed.")
        raise HTTPException(
            status_code=502,
            detail="Question answering service failed.",
        ) from exc
