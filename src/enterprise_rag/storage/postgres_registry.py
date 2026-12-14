"""PostgreSQL registry for persistent document metadata."""

from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row

from enterprise_rag.ingestion.schemas import DocumentChunk


class PostgresRegistry:
    """Store documents and chunks in a PostgreSQL database."""

    def __init__(
        self,
        connection_string: str,
        connect_timeout: int = 10,
    ) -> None:
        if not connection_string.strip():
            raise ValueError("PostgreSQL connection string cannot be empty.")

        if connect_timeout <= 0:
            raise ValueError("Connection timeout must be positive.")

        self.connection_string = connection_string
        self.connect_timeout = connect_timeout

    def _connect(self) -> psycopg.Connection:
        """Create a PostgreSQL connection."""

        return psycopg.connect(
            self.connection_string,
            connect_timeout=self.connect_timeout,
            row_factory=dict_row,
        )

    @staticmethod
    def _now() -> datetime:
        """Return a timezone-aware UTC timestamp."""

        return datetime.now(UTC)

    @staticmethod
    def _serialize_document(
        row: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Normalize a database document record."""

        if row is None:
            return None

        document = dict(row)

        for field in ("created_at", "updated_at"):
            value = document.get(field)

            if isinstance(value, datetime):
                document[field] = value.isoformat()

        return document

    def initialize(self) -> None:
        """Create the PostgreSQL database schema."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL,
                    updated_at TIMESTAMPTZ NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,

                    FOREIGN KEY (document_id)
                        REFERENCES documents(id)
                        ON DELETE CASCADE
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_chunks_document
                ON chunks(document_id)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_status
                ON documents(status)
                """
            )

    def create_document(
        self,
        document_id: str,
        filename: str,
        stored_path: str,
        content_type: str,
    ) -> None:
        """Register a newly uploaded document."""

        now = self._now()

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id,
                    filename,
                    stored_path,
                    content_type,
                    status,
                    created_at,
                    updated_at
                )
                VALUES (%s, %s, %s, %s, 'processing', %s, %s)
                """,
                (
                    document_id,
                    filename,
                    stored_path,
                    content_type,
                    now,
                    now,
                ),
            )

    def save_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Persist document chunks."""

        if not chunks:
            return

        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        document_id,
                        filename,
                        chunk_index,
                        page_number,
                        text,
                        start_char,
                        end_char
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)

                    ON CONFLICT (chunk_id) DO UPDATE SET
                        filename = EXCLUDED.filename,
                        text = EXCLUDED.text,
                        page_number = EXCLUDED.page_number,
                        start_char = EXCLUDED.start_char,
                        end_char = EXCLUDED.end_char
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.document_id,
                            chunk.filename,
                            chunk.chunk_index,
                            chunk.page_number,
                            chunk.text,
                            chunk.start_char,
                            chunk.end_char,
                        )
                        for chunk in chunks
                    ],
                )

    def mark_ready(
        self,
        document_id: str,
        chunk_count: int,
    ) -> None:
        """Mark a successfully indexed document as ready."""

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = 'ready',
                    error_message = NULL,
                    chunk_count = %s,
                    updated_at = %s
                WHERE id = %s
                """,
                (chunk_count, self._now(), document_id),
            )

    def mark_failed(
        self,
        document_id: str,
        error: str,
    ) -> None:
        """Record document processing failure."""

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    error_message = %s,
                    updated_at = %s
                WHERE id = %s
                """,
                (error[:2000], self._now(), document_id),
            )

    def get_document(
        self,
        document_id: str,
    ) -> dict[str, Any] | None:
        """Retrieve a document record."""

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE id = %s
                """,
                (document_id,),
            ).fetchone()

        return self._serialize_document(row)

    def list_documents(self) -> list[dict[str, Any]]:
        """List all registered documents."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()

        return [
            self._serialize_document(row)
            for row in rows
        ]

    def list_ready_chunks(self) -> list[DocumentChunk]:
        """Retrieve chunks belonging to successfully indexed documents."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT c.*
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.status = 'ready'
                ORDER BY c.document_id, c.chunk_index
                """
            ).fetchall()

        return [
            DocumentChunk(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                filename=row["filename"],
                chunk_index=row["chunk_index"],
                page_number=row["page_number"],
                text=row["text"],
                start_char=row["start_char"],
                end_char=row["end_char"],
            )
            for row in rows
        ]

    def delete_chunks(self, document_id: str) -> None:
        """Delete chunks associated with a document."""

        with self._connect() as connection:
            connection.execute(
                """
                DELETE FROM chunks
                WHERE document_id = %s
                """,
                (document_id,),
            )

    def delete_document(self, document_id: str) -> None:
        """Delete a document and its associated chunks."""

        with self._connect() as connection:
            connection.execute(
                """
                DELETE FROM documents
                WHERE id = %s
                """,
                (document_id,),
            )