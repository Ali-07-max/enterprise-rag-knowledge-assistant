"""Tests for document registry selection."""

import pytest

from enterprise_rag.core.config import Settings
from enterprise_rag.storage.postgres_registry import PostgresRegistry
from enterprise_rag.storage.registry_factory import create_registry
from enterprise_rag.storage.sqlite_registry import SQLiteRegistry


def test_sqlite_is_the_default_registry(tmp_path):
    settings = Settings(
        _env_file=None,
        sqlite_path=tmp_path / "metadata.sqlite3",
    )

    registry = create_registry(settings)

    assert isinstance(registry, SQLiteRegistry)


def test_postgres_registry_is_selected():
    settings = Settings(
        _env_file=None,
        registry_backend="postgres",
        postgres_dsn="postgresql://user:password@localhost:5432/test",
    )

    registry = create_registry(settings)

    assert isinstance(registry, PostgresRegistry)
    assert registry.connection_string == (
        "postgresql://user:password@localhost:5432/test"
    )


def test_postgres_requires_connection_string():
    settings = Settings(
        _env_file=None,
        registry_backend="postgres",
    )

    with pytest.raises(ValueError, match="POSTGRES_DSN is required"):
        create_registry(settings)