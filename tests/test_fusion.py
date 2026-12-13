"""Unit tests for src.hybrid.fusion (Standard RRF and Weighted RRF)."""

from __future__ import annotations

import pytest

from src.hybrid.fusion import (
    RankedCandidate,
    reciprocal_rank_fusion,
    weighted_reciprocal_rank_fusion,
)


def test_rrf_hand_calculated_both_and_single_list() -> None:
    # k = 60:
    # doc_A at BM25 rank 1, Semantic rank 2 -> 1/61 + 1/62
    # doc_B at BM25 rank 2 only              -> 1/62
    # doc_C at Semantic rank 1 only          -> 1/61
    bm25 = [
        RankedCandidate(doc_id="doc_A", rank=1, score=12.5, category="sci.space"),
        RankedCandidate(doc_id="doc_B", rank=2, score=9.0, category="sci.space"),
    ]
    semantic = [
        RankedCandidate(doc_id="doc_C", rank=1, score=0.85, category="sci.space"),
        RankedCandidate(doc_id="doc_A", rank=2, score=0.72, category="sci.space"),
    ]

    fused = reciprocal_rank_fusion(bm25, semantic, k=60)
    by_id = {item.doc_id: item for item in fused}

    assert [item.doc_id for item in fused] == ["doc_A", "doc_C", "doc_B"]
    assert [item.final_rank for item in fused] == [1, 2, 3]

    assert by_id["doc_A"].final_score == pytest.approx((1.0 / 61.0) + (1.0 / 62.0))
    assert by_id["doc_A"].bm25_rank == 1
    assert by_id["doc_A"].semantic_rank == 2
    assert by_id["doc_A"].retrieved_by == ("bm25", "semantic")

    assert by_id["doc_C"].final_score == pytest.approx(1.0 / 61.0)
    assert by_id["doc_C"].bm25_rank is None
    assert by_id["doc_C"].semantic_rank == 1
    assert by_id["doc_C"].retrieved_by == ("semantic",)

    assert by_id["doc_B"].final_score == pytest.approx(1.0 / 62.0)
    assert by_id["doc_B"].bm25_rank == 2
    assert by_id["doc_B"].semantic_rank is None
    assert by_id["doc_B"].retrieved_by == ("bm25",)


def test_rrf_different_rankings_and_empty_lists() -> None:
    assert reciprocal_rank_fusion([], [], k=60) == []

    bm25_only = [RankedCandidate(doc_id="d1", rank=1, score=4.0)]
    res_left = reciprocal_rank_fusion(bm25_only, [], k=60)
    assert len(res_left) == 1
    assert res_left[0].final_score == pytest.approx(1.0 / 61.0)

    sem_only = [RankedCandidate(doc_id="d2", rank=3, score=0.5)]
    res_right = reciprocal_rank_fusion([], sem_only, k=60)
    assert len(res_right) == 1
    assert res_right[0].final_score == pytest.approx(1.0 / 63.0)


def test_rrf_deduplicates_duplicate_doc_ids_and_rejects_zero_rank() -> None:
    bm25 = [
        RankedCandidate(doc_id="doc_1", rank=1, score=10.0),
        RankedCandidate(doc_id="doc_1", rank=2, score=8.0),
        RankedCandidate(doc_id="doc_2", rank=3, score=5.0),
    ]
    fused = reciprocal_rank_fusion(bm25, [], k=60)
    assert len(fused) == 2
    assert fused[0].doc_id == "doc_1"
    assert fused[0].bm25_rank == 1
    assert fused[0].final_score == pytest.approx(1.0 / 61.0)

    with pytest.raises(ValueError, match="1-based integer >= 1"):
        RankedCandidate(doc_id="doc_bad", rank=0, score=1.0)


def test_rrf_invalid_smoothing_constant_and_deterministic_ties() -> None:
    for bad_k in (0, -10, float("nan"), float("inf"), True):
        with pytest.raises((ValueError, TypeError)):
            reciprocal_rank_fusion([], [], k=bad_k)  # type: ignore[arg-type]

    # doc_b and doc_a tie at identical RRF score -> doc_a precedes doc_b
    bm25 = [RankedCandidate(doc_id="doc_b", rank=1, score=5.0)]
    sem = [RankedCandidate(doc_id="doc_a", rank=1, score=0.9)]
    fused = reciprocal_rank_fusion(bm25, sem, k=60)
    assert [item.doc_id for item in fused] == ["doc_a", "doc_b"]
    assert fused[0].final_score == pytest.approx(fused[1].final_score)


def test_weighted_rrf_equal_different_and_zero_weights() -> None:
    bm25 = [RankedCandidate(doc_id="doc_lex", rank=1, score=10.0)]
    sem = [RankedCandidate(doc_id="doc_sem", rank=1, score=0.9)]

    # Equal weights (0.5, 0.5)
    equal = weighted_reciprocal_rank_fusion(
        bm25, sem, k=60, lexical_weight=0.5, semantic_weight=0.5
    )
    assert [item.doc_id for item in equal] == ["doc_lex", "doc_sem"]
    assert equal[0].final_score == pytest.approx(0.5 * (1.0 / 61.0))

    # Different weights (0.7, 0.3) - weights are NOT silently normalized
    weighted = weighted_reciprocal_rank_fusion(
        bm25, sem, k=60, lexical_weight=2.0, semantic_weight=0.5
    )
    assert weighted[0].doc_id == "doc_lex"
    assert weighted[0].final_score == pytest.approx(2.0 * (1.0 / 61.0))
    assert weighted[1].final_score == pytest.approx(0.5 * (1.0 / 61.0))

    # Zero lexical weight -> semantic wins
    zero_lex = weighted_reciprocal_rank_fusion(
        bm25, sem, k=60, lexical_weight=0.0, semantic_weight=0.8
    )
    assert zero_lex[0].doc_id == "doc_sem"
    assert zero_lex[0].final_score == pytest.approx(0.8 * (1.0 / 61.0))
    assert zero_lex[1].final_score == 0.0

    # Zero semantic weight -> lexical wins
    zero_sem = weighted_reciprocal_rank_fusion(
        bm25, sem, k=60, lexical_weight=0.8, semantic_weight=0.0
    )
    assert zero_sem[0].doc_id == "doc_lex"
    assert zero_sem[0].final_score == pytest.approx(0.8 * (1.0 / 61.0))
    assert zero_sem[1].final_score == 0.0

    # Both weights zero must raise validation error
    with pytest.raises(ValueError, match="greater than 0.0"):
        weighted_reciprocal_rank_fusion(
            bm25, sem, k=60, lexical_weight=0.0, semantic_weight=0.0
        )

    with pytest.raises(ValueError, match=">= 0.0"):
        weighted_reciprocal_rank_fusion(
            bm25, sem, k=60, lexical_weight=-0.5, semantic_weight=0.5
        )
