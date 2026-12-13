"""Application health endpoints."""

from fastapi import APIRouter

router = APIRouter(tags=["Health"])


@router.get("/healthz")
def health() -> dict[str, str]:
    """Application liveness check."""

    return {"status": "ok"}
