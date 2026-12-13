"""Ranking fusion algorithms."""

from collections.abc import Sequence
from dataclasses import replace

from enterprise_rag.retrieval.schemas import SearchHit


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[SearchHit]],
    k: int = 60,
    limit: int = 10,
) -> list[SearchHit]:
    """
    Combine ranked result lists using Reciprocal Rank Fusion.

    Raw retrieval scores are deliberately ignored. Only ranking positions
    contribute to the final fusion score.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    fused_scores: dict[str, float] = {}
    representative_hits: dict[str, SearchHit] = {}

    for results in result_lists:
        seen_in_list: set[str] = set()

        for rank, hit in enumerate(results, start=1):
            if hit.chunk_id in seen_in_list:
                continue

            seen_in_list.add(hit.chunk_id)

            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)

            representative_hits.setdefault(hit.chunk_id, hit)

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: (
            -fused_scores[chunk_id],
            chunk_id,
        ),
    )

    return [
        replace(
            representative_hits[chunk_id],
            score=fused_scores[chunk_id],
        )
        for chunk_id in ranked_ids[:limit]
    ]
