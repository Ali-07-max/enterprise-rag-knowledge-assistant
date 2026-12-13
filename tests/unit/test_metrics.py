"""Tests for retrieval evaluation metrics."""

import pytest

from enterprise_rag.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"a", "c", "e"}

    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_precision_at_k():
    retrieved = ["a", "b", "c", "d"]
    relevant = {"a", "c"}

    assert precision_at_k(retrieved, relevant, k=4) == pytest.approx(0.5)


def test_reciprocal_rank():
    retrieved = ["a", "b", "c"]
    relevant = {"c"}

    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1 / 3)


def test_reciprocal_rank_when_missing():
    retrieved = ["a", "b"]
    relevant = {"c"}

    assert reciprocal_rank(retrieved, relevant) == 0.0


def test_ndcg_at_k():
    retrieved = ["a", "b", "c"]
    relevant = {"a", "c"}

    assert ndcg_at_k(retrieved, relevant) == pytest.approx((1 + 1 / 2) / (1 + 1 / 1.5849625007))


def test_metrics_reject_empty_relevance():
    with pytest.raises(ValueError):
        recall_at_k(["a", "b"], set(), k=2)


def test_metrics_reject_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, k=0)


def test_metrics_reject_duplicate_retrieved_ids():
    with pytest.raises(ValueError):
        recall_at_k(["a", "a"], {"a"}, k=2)
