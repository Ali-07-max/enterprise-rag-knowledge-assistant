"""Tests for the embedding service."""

import pytest

from enterprise_rag.retrieval.embeddings import FastEmbedder


class FakeModel:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def embed(self, texts: list[str], batch_size: int = 32):
        return iter([[0.1, 0.2, 0.3] for _ in texts])


def test_embed_documents(monkeypatch):
    monkeypatch.setattr(
        "enterprise_rag.retrieval.embeddings.TextEmbedding",
        FakeModel,
    )

    embedder = FastEmbedder()

    vectors = embedder.embed_documents(["Company policy"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 3


def test_embed_query(monkeypatch):
    monkeypatch.setattr(
        "enterprise_rag.retrieval.embeddings.TextEmbedding",
        FakeModel,
    )

    embedder = FastEmbedder()

    vector = embedder.embed_query("Annual leave policy")

    assert vector == [0.1, 0.2, 0.3]


def test_reject_empty_query(monkeypatch):
    monkeypatch.setattr(
        "enterprise_rag.retrieval.embeddings.TextEmbedding",
        FakeModel,
    )

    embedder = FastEmbedder()

    with pytest.raises(ValueError):
        embedder.embed_query("")


def test_reject_invalid_batch_size():
    with pytest.raises(ValueError):
        FastEmbedder.__new__(FastEmbedder).__init__(batch_size=0)
