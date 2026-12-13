"""Document management API routes."""

import logging
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/api/v1/documents", tags=["Documents"])
logger = logging.getLogger(__name__)


@router.post("", status_code=201)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File()],
) -> dict:
    """Upload, parse, chunk, embed, and index a document."""

    services = request.app.state.services

    try:
        content = await file.read(services.settings.max_file_bytes + 1)

        if len(content) > services.settings.max_file_bytes:
            raise HTTPException(
                status_code=413,
                detail="Uploaded file exceeds the maximum allowed size.",
            )

        return await run_in_threadpool(
            services.ingestion.ingest_bytes,
            content,
            file.filename or "",
        )

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document ingestion failed.")
        raise HTTPException(
            status_code=500,
            detail="Document ingestion failed.",
        ) from exc
    finally:
        await file.close()


@router.get("")
def list_documents(request: Request) -> list[dict]:
    """List registered documents."""

    return request.app.state.services.registry.list_documents()


@router.get("/{document_id}")
def get_document(document_id: str, request: Request) -> dict:
    """Get document metadata and processing status."""

    document = request.app.state.services.registry.get_document(document_id)

    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    return document


@router.delete("/{document_id}")
def delete_document(document_id: str, request: Request) -> dict:
    """Delete a document and its indexed representations."""

    deleted = request.app.state.services.ingestion.delete_document(document_id)

    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")

    return {"document_id": document_id, "deleted": True}
