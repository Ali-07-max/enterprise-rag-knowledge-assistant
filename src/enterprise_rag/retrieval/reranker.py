"""Cross-encoder reranking using FastEmbed."""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from math import isfinite
from typing import Protocol

from enterprise_rag.retrieval.schemas import SearchHit

DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class CrossEncoderModel(Protocol):
    """Interface for cross-encoder implementations."""

    def rerank(
        self,
        query: str,
        documents: Iterable[str],
        batch_size: int = 64,
    ) -> Iterable[float]: ...


class CrossEncoderReranker:
    """Rerank retrieved chunks using query-document relevance scores."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        batch_size: int = 16,
        threads: int = 2,
        model: CrossEncoderModel | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero.")

        if threads < 1:
            raise ValueError("threads must be greater than zero.")

        self.model_name = model_name
        self.batch_size = batch_size

        if model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            model = TextCrossEncoder(
                model_name=model_name,
                threads=threads,
            )

        self._model = model

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        top_k: int = 5,
    ) -> list[SearchHit]:
        """Reorder retrieved chunks by cross-encoder relevance."""

        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if not hits:
            return []

        scores = list(
            self._model.rerank(
                query,
                [hit.text for hit in hits],
                batch_size=self.batch_size,
            )
        )

        if len(scores) != len(hits):
            raise RuntimeError(
                "Cross-encoder returned a different number of scores than the number of documents."
            )

        scored_hits = []

        for hit, raw_score in zip(hits, scores, strict=True):
            score = float(raw_score)

            if not isfinite(score):
                raise RuntimeError("Cross-encoder returned a non-finite score.")

            # Preserve the original RRF score.
            scored_hits.append(
                (
                    replace(hit, rerank_score=score),
                    score,
                )
            )

        scored_hits.sort(key=lambda item: (-item[1], item[0].chunk_id))

        return [hit for hit, _ in scored_hits[:top_k]]
