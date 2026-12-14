"""Factory for selecting the document registry implementation."""

from enterprise_rag.core.config import Settings
from enterprise_rag.storage.postgres_registry import PostgresRegistry
from enterprise_rag.storage.registry import DocumentRegistry
from enterprise_rag.storage.sqlite_registry import SQLiteRegistry


def create_registry(settings: Settings) -> DocumentRegistry:
    """Construct the configured document registry."""

    if settings.registry_backend == "sqlite":
        return SQLiteRegistry(settings.sqlite_path)

    if settings.registry_backend == "postgres":
        connection_string = settings.postgres_dsn.get_secret_value().strip()

        if not connection_string:
            raise ValueError(
                "POSTGRES_DSN is required when REGISTRY_BACKEND=postgres."
            )

        return PostgresRegistry(
            connection_string=connection_string,
            connect_timeout=settings.postgres_connect_timeout,
        )

    raise ValueError(
        f"Unsupported registry backend: {settings.registry_backend}"
    )