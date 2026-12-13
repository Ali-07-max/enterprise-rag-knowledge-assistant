"""Persistent SQLite registry for documents and extracted chunks."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterprise_rag.ingestion.schemas import DocumentChunk


class SQLiteRegistry:
    """Store document metadata and chunks persistently."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")

        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).isoformat()

    def initialize(self) -> None:
        """Create the database schema."""

        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")

            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,

                    FOREIGN KEY(document_id)
                        REFERENCES documents(id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_document
                ON chunks(document_id);

                CREATE INDEX IF NOT EXISTS idx_documents_status
                ON documents(status);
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
                    id, filename, stored_path, content_type,
                    status, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, 'processing', ?, ?)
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
            connection.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, document_id, filename,
                    chunk_index, page_number, text,
                    start_char, end_char
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    filename = excluded.filename,
                    text = excluded.text,
                    page_number = excluded.page_number,
                    start_char = excluded.start_char,
                    end_char = excluded.end_char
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

    def mark_ready(self, document_id: str, chunk_count: int) -> None:
        """Mark a successfully indexed document as ready."""

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = 'ready',
                    error_message = NULL,
                    chunk_count = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (chunk_count, self._now(), document_id),
            )

    def mark_failed(self, document_id: str, error: str) -> None:
        """Record document processing failure."""

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    error_message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (error[:2000], self._now(), document_id),
            )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Retrieve a document record."""

        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()

            return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        """List registered documents."""

        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()

            return [dict(row) for row in rows]

    def list_ready_chunks(self) -> list[DocumentChunk]:
        """Load chunks belonging to successfully indexed documents."""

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
        """Remove chunks for a document."""

        with self._connect() as connection:
            connection.execute(
                "DELETE FROM chunks WHERE document_id = ?",
                (document_id,),
            )

    def delete_document(self, document_id: str) -> None:
        """Delete a document and its chunks."""

        with self._connect() as connection:
            connection.execute(
                "DELETE FROM documents WHERE id = ?",
                (document_id,),
            )
