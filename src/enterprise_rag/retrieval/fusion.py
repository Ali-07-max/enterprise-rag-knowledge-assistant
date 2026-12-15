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
    Combine ranked result lists while preserving original retrieval scores.

    RRF uses ranking positions to calculate fusion scores. Original
    dense and BM25 scores remain available independently.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if limit <= 0:
        raise ValueError("limit must be greater than zero.")

    fused_scores: dict[str, float] = {}
    representative_hits: dict[str, SearchHit] = {}

    dense_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}

    for results in result_lists:
        seen_in_list: set[str] = set()

        for rank, hit in enumerate(results, start=1):
            if hit.chunk_id in seen_in_list:
                continue

            seen_in_list.add(hit.chunk_id)

            chunk_id = hit.chunk_id

            fused_scores[chunk_id] = (
                fused_scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            )

            representative_hits.setdefault(chunk_id, hit)

            if hit.dense_score is not None:
                dense_scores.setdefault(chunk_id, hit.dense_score)

            if hit.bm25_score is not None:
                bm25_scores.setdefault(chunk_id, hit.bm25_score)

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
            dense_score=dense_scores.get(
                chunk_id,
                representative_hits[chunk_id].dense_score,
            ),
            bm25_score=bm25_scores.get(
                chunk_id,
                representative_hits[chunk_id].bm25_score,
            ),
            rrf_score=fused_scores[chunk_id],
        )
        for chunk_id in ranked_ids[:limit]
    ]