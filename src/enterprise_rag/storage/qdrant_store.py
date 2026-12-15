"""Qdrant storage for document chunks and dense vectors."""

from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from enterprise_rag.ingestion.schemas import DocumentChunk
from enterprise_rag.retrieval.schemas import SearchHit


class QdrantVectorStore:
    """Manage document vectors and similarity retrieval."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        vector_size: int,
    ) -> None:
        if vector_size <= 0:
            raise ValueError("vector_size must be greater than zero.")

        self.client = client
        self.collection_name = collection_name
        self.vector_size = vector_size

    def ensure_collection(self) -> None:
        """Create the collection and ensure required payload indexes."""

        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        self._ensure_document_id_index()

    def _ensure_document_id_index(self) -> None:
        """Ensure document_id has a keyword payload index."""

        collection_info = self.client.get_collection(self.collection_name)
        payload_schema = collection_info.payload_schema or {}

        if "document_id" in payload_schema:
            return

        self.client.create_payload_index(
            collection_name=self.collection_name,
            field_name="document_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
    @staticmethod
    def _point_id(chunk_id: str) -> str:
        """Generate a stable UUID from the application chunk ID."""

        return str(uuid5(NAMESPACE_URL, f"enterprise-rag:{chunk_id}"))

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        """Store chunks and their embeddings."""

        if len(chunks) != len(vectors):
            raise ValueError("Every chunk must have exactly one embedding.")

        if not chunks:
            return

        self.ensure_collection()

        points = []

        for chunk, vector in zip(chunks, vectors, strict=True):
            if len(vector) != self.vector_size:
                raise ValueError(f"Expected {self.vector_size} dimensions, received {len(vector)}.")

            payload = {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "filename": chunk.filename,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            }

            if chunk.page_number is not None:
                payload["page_number"] = chunk.page_number

            points.append(
                models.PointStruct(
                    id=self._point_id(chunk.chunk_id),
                    vector=list(vector),
                    payload=payload,
                )
            )

        self.client.upload_points(
            collection_name=self.collection_name,
            points=points,
            batch_size=64,
            max_retries=3,
            wait=True,
        )

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
    ) -> list[SearchHit]:
        """Retrieve semantically similar chunks."""

        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Expected {self.vector_size} dimensions, received {len(query_vector)}."
            )

        if not self.client.collection_exists(self.collection_name):
            return []

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(query_vector),
            limit=limit,
            with_payload=True,
        )

        return [
            SearchHit(
                chunk_id=str(point.payload["chunk_id"]),
                document_id=str(point.payload["document_id"]),
                filename=str(point.payload["filename"]),
                text=str(point.payload["text"]),
                page_number=point.payload.get("page_number"),
                chunk_index=int(point.payload["chunk_index"]),
                score=float(point.score),
                dense_score=float(point.score),
            )
            for point in response.points
        ]

    def delete_document(self, document_id: str) -> None:
        """Delete all vectors belonging to a document."""

        if not self.client.collection_exists(self.collection_name):
            return

        self._ensure_document_id_index()

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
