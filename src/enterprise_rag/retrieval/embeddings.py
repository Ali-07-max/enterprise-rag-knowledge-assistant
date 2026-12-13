"""CPU-based text embedding generation using FastEmbed."""

from fastembed import TextEmbedding

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_VECTOR_SIZE = 384


class FastEmbedder:
    """Generate dense embeddings for documents and user queries."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero.")

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name=model_name)

    @staticmethod
    def _convert_vector(vector) -> list[float]:
        """Convert array-like or list vectors into standard Python floats."""
        return [float(value) for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple document chunks."""

        if not texts:
            return []

        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Document texts must not be empty.")

        vectors = self._model.embed(
            texts,
            batch_size=self.batch_size,
        )

        return [self._convert_vector(vector) for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a single search query."""

        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        vector = next(self._model.embed([query], batch_size=1))

        return self._convert_vector(vector)
