"""Retrieval evaluation metrics."""

import math
from collections.abc import Sequence


def _validate(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int,
) -> None:
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not relevant:
        raise ValueError("Relevant document IDs cannot be empty.")

    if len(retrieved) != len(set(retrieved)):
        raise ValueError("Retrieved IDs must be unique.")


def recall_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int = 5,
) -> float:
    """Fraction of relevant chunks retrieved within top K."""

    _validate(retrieved, relevant, k)

    found = set(retrieved[:k]) & relevant

    return len(found) / len(relevant)


def precision_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int = 5,
) -> float:
    """Fraction of top K retrieval positions that are relevant."""

    _validate(retrieved, relevant, k)

    found = set(retrieved[:k]) & relevant

    return len(found) / k


def reciprocal_rank(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int = 10,
) -> float:
    """Reciprocal rank of the first relevant result."""

    _validate(retrieved, relevant, k)

    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved: Sequence[str],
    relevant: set[str],
    k: int = 5,
) -> float:
    """Normalized discounted cumulative gain for binary relevance."""

    _validate(retrieved, relevant, k)

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved[:k], start=1)
        if chunk_id in relevant
    )

    ideal_count = min(len(relevant), k)

    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))

    return dcg / idcg if idcg else 0.0
