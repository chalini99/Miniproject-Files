"""Reciprocal Rank Fusion (RRF) and Weighted RRF algorithms for MINISEARCH AI."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RankedCandidate:
    """Single ranked document entry produced by a retriever list."""

    doc_id: str
    rank: int
    score: float
    category: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.doc_id, str) or not self.doc_id.strip():
            raise ValueError("doc_id must be a non-empty string.")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError("rank must be a 1-based integer >= 1.")


@dataclass(frozen=True)
class FusedCandidate:
    """Merged document entry with rank-based RRF score and source attribution."""

    doc_id: str
    category: str | None
    final_score: float
    final_rank: int
    bm25_rank: int | None
    bm25_score: float | None
    semantic_rank: int | None
    semantic_similarity: float | None
    bm25_rrf: float
    semantic_rrf: float
    bm25_contribution: float
    semantic_contribution: float
    retrieved_by: tuple[str, ...]


def validate_rrf_k(k: float) -> int | float:
    """Validate that RRF smoothing constant ``k`` is finite and strictly positive."""
    if isinstance(k, bool) or not isinstance(k, (int, float)):
        raise TypeError(f"RRF smoothing constant k must be numeric, got {type(k).__name__}.")
    if not math.isfinite(k) or k <= 0:
        raise ValueError("RRF smoothing constant k must be a finite number > 0.")
    return k


def validate_fusion_weights(
    lexical_weight: float,
    semantic_weight: float,
) -> tuple[float, float]:
    """Validate weights ``alpha`` and ``beta`` without silently normalizing them."""
    for name, val in (
        ("lexical_weight", lexical_weight),
        ("semantic_weight", semantic_weight),
    ):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise TypeError(f"{name} must be numeric, got {type(val).__name__}.")
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be a finite number >= 0.0.")

    lex = float(lexical_weight)
    sem = float(semantic_weight)
    if (lex + sem) <= 0.0:
        raise ValueError(
            "At least one of lexical_weight or semantic_weight must be greater than 0.0."
        )
    return lex, sem


def _deduplicate_candidates(
    candidates: Sequence[RankedCandidate],
) -> dict[str, RankedCandidate]:
    """Deduplicate candidates by doc_id, retaining the first occurrence."""
    deduped: dict[str, RankedCandidate] = {}
    for item in candidates:
        if item.doc_id not in deduped:
            deduped[item.doc_id] = item
    return deduped


def _fuse_with_weights(
    bm25_results: Sequence[RankedCandidate],
    semantic_results: Sequence[RankedCandidate],
    *,
    k: float,
    lexical_weight: float,
    semantic_weight: float,
) -> list[FusedCandidate]:
    """Merge BM25 and semantic candidate lists using (weighted) RRF."""
    bm25_map = _deduplicate_candidates(bm25_results)
    semantic_map = _deduplicate_candidates(semantic_results)

    all_doc_ids = sorted(set(bm25_map) | set(semantic_map))
    if not all_doc_ids:
        return []

    preliminary: list[FusedCandidate] = []
    for doc_id in all_doc_ids:
        bm25_item = bm25_map.get(doc_id)
        sem_item = semantic_map.get(doc_id)

        bm25_rank = bm25_item.rank if bm25_item is not None else None
        bm25_score = bm25_item.score if bm25_item is not None else None
        sem_rank = sem_item.rank if sem_item is not None else None
        sem_score = sem_item.score if sem_item is not None else None

        bm25_rrf = (1.0 / (k + bm25_rank)) if bm25_rank is not None else 0.0
        sem_rrf = (1.0 / (k + sem_rank)) if sem_rank is not None else 0.0

        bm25_contrib = lexical_weight * bm25_rrf
        sem_contrib = semantic_weight * sem_rrf
        final_score = bm25_contrib + sem_contrib

        category = (
            bm25_item.category
            if bm25_item is not None and bm25_item.category is not None
            else (sem_item.category if sem_item is not None else None)
        )

        sources: list[str] = []
        if bm25_item is not None:
            sources.append("bm25")
        if sem_item is not None:
            sources.append("semantic")

        preliminary.append(
            FusedCandidate(
                doc_id=doc_id,
                category=category,
                final_score=final_score,
                final_rank=0,
                bm25_rank=bm25_rank,
                bm25_score=bm25_score,
                semantic_rank=sem_rank,
                semantic_similarity=sem_score,
                bm25_rrf=bm25_rrf,
                semantic_rrf=sem_rrf,
                bm25_contribution=bm25_contrib,
                semantic_contribution=sem_contrib,
                retrieved_by=tuple(sources),
            )
        )

    # Deterministic ordering: descending RRF score, then lexicographical doc_id.
    preliminary.sort(key=lambda item: (-item.final_score, item.doc_id))

    return [
        FusedCandidate(
            doc_id=item.doc_id,
            category=item.category,
            final_score=item.final_score,
            final_rank=rank,
            bm25_rank=item.bm25_rank,
            bm25_score=item.bm25_score,
            semantic_rank=item.semantic_rank,
            semantic_similarity=item.semantic_similarity,
            bm25_rrf=item.bm25_rrf,
            semantic_rrf=item.semantic_rrf,
            bm25_contribution=item.bm25_contribution,
            semantic_contribution=item.semantic_contribution,
            retrieved_by=item.retrieved_by,
        )
        for rank, item in enumerate(preliminary, start=1)
    ]


def reciprocal_rank_fusion(
    bm25_results: Sequence[RankedCandidate],
    semantic_results: Sequence[RankedCandidate],
    *,
    k: float = 60,
) -> list[FusedCandidate]:
    """Combine BM25 and semantic rankings using standard Reciprocal Rank Fusion.

    Formula:
        ``RRF(d) = 1 / (k + BM25_rank) + 1 / (k + Semantic_rank)``
        where missing documents contribute ``0.0`` for that list.
    """
    valid_k = validate_rrf_k(k)
    return _fuse_with_weights(
        bm25_results,
        semantic_results,
        k=valid_k,
        lexical_weight=1.0,
        semantic_weight=1.0,
    )


def weighted_reciprocal_rank_fusion(
    bm25_results: Sequence[RankedCandidate],
    semantic_results: Sequence[RankedCandidate],
    *,
    k: float = 60,
    lexical_weight: float = 0.5,
    semantic_weight: float = 0.5,
) -> list[FusedCandidate]:
    """Combine BM25 and semantic rankings using Weighted Reciprocal Rank Fusion.

    Formula:
        ``Weighted_RRF(d) = alpha * RRF_BM25(d) + beta * RRF_Semantic(d)``
        Weights ``alpha`` and ``beta`` are used directly without silent normalization.
    """
    valid_k = validate_rrf_k(k)
    lex_w, sem_w = validate_fusion_weights(lexical_weight, semantic_weight)
    return _fuse_with_weights(
        bm25_results,
        semantic_results,
        k=valid_k,
        lexical_weight=lex_w,
        semantic_weight=sem_w,
    )
