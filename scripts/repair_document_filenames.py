"""Repair legacy filenames in SQLite chunks and Qdrant payloads."""

import argparse
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient, models

from enterprise_rag.core.config import Settings


def get_qdrant_points(client, collection_name, document_id):
    """Retrieve all Qdrant points belonging to one document."""

    points = []
    offset = None

    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        ]
    )

    while True:
        batch, offset = client.scroll(
            collection_name=collection_name,
            scroll_filter=document_filter,
            limit=256,
            offset=offset,
            with_payload=["document_id", "chunk_id", "filename"],
            with_vectors=False,
        )

        points.extend(batch)

        if offset is None:
            break

    return points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the metadata repair. Without this flag, run a dry run.",
    )
    args = parser.parse_args()

    settings = Settings()
    database_path = Path(settings.sqlite_path)

    if not database_path.exists():
        raise SystemExit(f"SQLite database not found: {database_path}")

    connection = sqlite3.connect(database_path, timeout=30)
    connection.row_factory = sqlite3.Row

    client = QdrantClient(
        url=settings.qdrant_url,
        timeout=settings.qdrant_timeout,
    )

    try:
        if not client.collection_exists(settings.qdrant_collection):
            raise RuntimeError("Configured Qdrant collection does not exist.")

        documents = connection.execute(
            """
            SELECT id, filename, status, chunk_count
            FROM documents
            WHERE status = 'ready'
            ORDER BY filename
            """
        ).fetchall()

        repairs = []

        print("========== METADATA REPAIR PREFLIGHT ==========")

        for document in documents:
            document_id = document["id"]
            original_filename = document["filename"]

            chunks = connection.execute(
                """
                SELECT chunk_id, filename
                FROM chunks
                WHERE document_id = ?
                ORDER BY chunk_index
                """,
                (document_id,),
            ).fetchall()

            if len(chunks) != document["chunk_count"]:
                raise RuntimeError(
                    f"SQLite chunk count mismatch for {original_filename}: "
                    f"expected {document['chunk_count']}, found {len(chunks)}."
                )

            qdrant_points = get_qdrant_points(
                client,
                settings.qdrant_collection,
                document_id,
            )

            sqlite_chunk_ids = {chunk["chunk_id"] for chunk in chunks}
            qdrant_chunk_ids = {
                point.payload["chunk_id"]
                for point in qdrant_points
                if point.payload and point.payload.get("chunk_id")
            }

            if (
                len(qdrant_points) != len(chunks)
                or qdrant_chunk_ids != sqlite_chunk_ids
            ):
                raise RuntimeError(
                    f"Qdrant/SQLite chunk ID mismatch for {original_filename}. "
                    "No metadata changes have been applied."
                )

            sqlite_mismatches = sum(
                chunk["filename"] != original_filename
                for chunk in chunks
            )

            qdrant_mismatches = sum(
                point.payload.get("filename") != original_filename
                for point in qdrant_points
            )

            print(f"\nDocument: {original_filename}")
            print(f"Chunks: {len(chunks)}")
            print(f"SQLite filename mismatches: {sqlite_mismatches}")
            print(f"Qdrant filename mismatches: {qdrant_mismatches}")

            repairs.append({
                "id": document_id,
                "filename": original_filename,
                "sqlite_mismatches": sqlite_mismatches,
                "qdrant_mismatches": qdrant_mismatches,
            })

        total_mismatches = sum(
            item["sqlite_mismatches"] + item["qdrant_mismatches"]
            for item in repairs
        )

        if total_mismatches == 0:
            print("\nNo metadata repairs required.")
            return

        if not args.apply:
            print("\nDRY RUN: No changes made.")
            print("Stop FastAPI before applying the repair.")
            print("Then run this script again with --apply.")
            return

        if connection.in_transaction:
            connection.commit()

        # Create a consistent SQLite backup before applying changes.
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup_path = database_path.with_name(
            f"{database_path.name}.backup-{timestamp}"
        )

        backup_connection = sqlite3.connect(backup_path)
        try:
            connection.backup(backup_connection)
        finally:
            backup_connection.close()

        print(f"\nSQLite backup created: {backup_path}")

        # Update Qdrant payloads without touching vectors.
        for item in repairs:
            if not item["qdrant_mismatches"]:
                continue

            document_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=item["id"]),
                    )
                ]
            )

            client.set_payload(
                collection_name=settings.qdrant_collection,
                payload={"filename": item["filename"]},
                points=document_filter,
                wait=True,
            )

            print(f"Updated Qdrant metadata: {item['filename']}")

        # Update SQLite chunk metadata using the document registry.
        connection.execute("BEGIN")

        for item in repairs:
            if item["sqlite_mismatches"]:
                connection.execute(
                    """
                    UPDATE chunks
                    SET filename = ?
                    WHERE document_id = ?
                    """,
                    (item["filename"], item["id"]),
                )

        connection.commit()
        print("Updated SQLite chunk metadata.")

        # Verify both stores after the repair.
        print("\n========== POST-REPAIR VERIFICATION ==========")

        for item in repairs:
            stored_names = connection.execute(
                """
                SELECT DISTINCT filename
                FROM chunks
                WHERE document_id = ?
                """,
                (item["id"],),
            ).fetchall()

            qdrant_points = get_qdrant_points(
                client,
                settings.qdrant_collection,
                item["id"],
            )

            sqlite_ok = all(
                row["filename"] == item["filename"]
                for row in stored_names
            )
            qdrant_ok = all(
                point.payload.get("filename") == item["filename"]
                for point in qdrant_points
            )

            print(
                f"{item['filename']}: "
                f"SQLite={'PASS' if sqlite_ok else 'FAIL'}, "
                f"Qdrant={'PASS' if qdrant_ok else 'FAIL'}"
            )

            if not sqlite_ok or not qdrant_ok:
                raise RuntimeError(
                    f"Post-repair verification failed for {item['filename']}."
                )

        print("\nMETADATA REPAIR SUCCESSFUL.")
        print("Existing vectors were not re-embedded.")

    finally:
        connection.close()
        client.close()


if __name__ == "__main__":
    main()
