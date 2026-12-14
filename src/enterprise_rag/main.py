"""FastAPI application entry point."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from enterprise_rag.api.routes.chat import router as chat_router
from enterprise_rag.api.routes.documents import router as documents_router
from enterprise_rag.api.routes.health import router as health_router
from enterprise_rag.core.config import Settings
from enterprise_rag.core.container import build_runtime


def create_app() -> FastAPI:
    """Create the application and manage shared service lifecycles."""

    settings = Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services = build_runtime(settings)
        app.state.services = services

        print(f"{settings.app_name} started successfully.")

        try:
            yield
        finally:
            services.close()
            print("Application resources released.")

    application = FastAPI(
        title="Enterprise RAG Knowledge Assistant",
        description=(
            "Document ingestion and evidence-grounded question answering "
            "using hybrid retrieval and reranking."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Accept", "Content-Type"],
    )

    application.include_router(health_router)
    application.include_router(documents_router)
    application.include_router(chat_router)

    return application


app = create_app()