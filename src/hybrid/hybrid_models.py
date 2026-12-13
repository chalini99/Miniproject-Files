"""Typed request, contribution, item, and response models for Phase 8 Hybrid Search."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum


class HybridMode(StrEnum):
    """Supported retrieval and fusion modes in ``HybridSearchService``."""

    BM25 = "bm25"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"
    WEIGHTED_HYBRID = "weighted_hybrid"

    @classmethod
    def parse(cls, value: str | HybridMode) -> HybridMode:
        """Parse a case-insensitive mode string into ``HybridMode``."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(
                f"Hybrid mode must be str or HybridMode, got {type(value).__name__}."
            )
        normalized = value.strip().lower()
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported hybrid mode {value!r}. "
                "Expected 'bm25', 'semantic', 'hybrid', or 'weighted_hybrid'."
            ) from exc


def _validate_positive_int(value: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{field_name} must be at least 1.")
    return value


def _validate_rrf_constant(value: float) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"rrf_k must be a numeric value, got {type(value).__name__}.")
    if not math.isfinite(value) or value <= 0:
        raise ValueError("rrf_k must be a finite number strictly greater than 0.")
    return value


def _validate_non_negative_weight(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be numeric, got {type(value).__name__}.")
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be a finite number >= 0.0.")
    return float(value)


@dataclass(frozen=True)
class HybridSearchRequest:
    """Validated request accepted by ``HybridSearchService``."""

    query: str | None
    mode: HybridMode | str = HybridMode.HYBRID
    top_k: int = 10
    rrf_k: int | float = 60
    lexical_weight: float = 0.5
    semantic_weight: float = 0.5
    candidate_k: int | None = None

    def __post_init__(self) -> None:
        if self.query is not None and not isinstance(self.query, str):
            raise TypeError(
                f"query must be str or None, got {type(self.query).__name__}."
            )

        parsed_mode = HybridMode.parse(self.mode)
        top_k_val = _validate_positive_int(self.top_k, "top_k")
        rrf_k_val = _validate_rrf_constant(self.rrf_k)
        lex_w = _validate_non_negative_weight(self.lexical_weight, "lexical_weight")
        sem_w = _validate_non_negative_weight(self.semantic_weight, "semantic_weight")

        if parsed_mode is HybridMode.WEIGHTED_HYBRID and (lex_w + sem_w) <= 0.0:
            raise ValueError(
                "At least one of lexical_weight or semantic_weight must be positive "
                "for weighted_hybrid mode."
            )

        if self.candidate_k is not None:
            _validate_positive_int(self.candidate_k, "candidate_k")

        object.__setattr__(self, "mode", parsed_mode)
        object.__setattr__(self, "top_k", top_k_val)
        object.__setattr__(self, "rrf_k", rrf_k_val)
        object.__setattr__(self, "lexical_weight", lex_w)
        object.__setattr__(self, "semantic_weight", sem_w)


@dataclass(frozen=True)
class RetrievalContribution:
    """Contribution of a single retrieval source toward a result's final score."""

    method: str
    rank: int | None
    raw_score: float | None
    rrf_score: float
    weight: float
    weighted_contribution: float


@dataclass(frozen=True)
class HybridSearchItem:
    """Single fused or baseline document result with full score explainability."""

    doc_id: str
    category: str | None
    final_score: float
    final_rank: int
    bm25_rank: int | None
    bm25_score: float | None
    semantic_rank: int | None
    semantic_similarity: float | None
    retrieved_by: tuple[str, ...]
    contributions: tuple[RetrievalContribution, ...]
    original_query: str


@dataclass(frozen=True)
class HybridSearchResponse:
    """Complete hybrid search response including timings and fusion metadata."""

    original_query: str
    mode: HybridMode
    top_k: int
    rrf_k: int | float
    lexical_weight: float
    semantic_weight: float
    total_candidates: int
    results: tuple[HybridSearchItem, ...]
    bm25_time_ms: float
    semantic_time_ms: float
    fusion_time_ms: float
    execution_time_ms: float
    semantic_embedding_time_ms: float = 0.0
    semantic_normalization_time_ms: float = 0.0
    semantic_faiss_time_ms: float = 0.0
    semantic_model_initialization_time_ms: float = 0.0


def format_hybrid_response(response: HybridSearchResponse) -> str:
    """Render a ``HybridSearchResponse`` into clear, explainable CLI text."""
    lines = [
        "MINISEARCH AI (Hybrid Search)",
        f"Query: {response.original_query}",
        f"Mode: {response.mode.value}",
        f"Top-K: {response.top_k} (Candidates merged: {response.total_candidates})",
    ]
    if response.mode is HybridMode.HYBRID:
        lines.append(f"RRF Config: k={response.rrf_k} (standard unweighted)")
    elif response.mode is HybridMode.WEIGHTED_HYBRID:
        lines.append(
            f"RRF Config: k={response.rrf_k}, "
            f"lexical_weight={response.lexical_weight}, "
            f"semantic_weight={response.semantic_weight}"
        )

    lines.extend(["", f"Results returned: {len(response.results)}"])

    if not response.results:
        lines.append("")
        if not response.original_query.strip():
            lines.append("No results returned (empty query).")
        else:
            lines.append("No matching documents found.")
        return "\n".join(lines)

    for item in response.results:
        category_display = item.category if item.category is not None else "unknown"
        retrieved_display = ", ".join(item.retrieved_by)
        bm25_info = (
            f"rank={item.bm25_rank}, score={item.bm25_score:.6f}"
            if item.bm25_rank is not None and item.bm25_score is not None
            else "not retrieved"
        )
        sem_info = (
            f"rank={item.semantic_rank}, cosine={item.semantic_similarity:.6f}"
            if item.semantic_rank is not None and item.semantic_similarity is not None
            else "not retrieved"
        )
        contrib_parts = [
            f"{c.method}={c.weighted_contribution:.6f}"
            for c in item.contributions
        ]
        lines.extend(
            [
                "",
                f"{item.final_rank}. Document: {item.doc_id}",
                f"   Category: {category_display}",
                f"   Final score: {item.final_score:.6f}",
                f"   Retrieved by: {retrieved_display}",
                f"   BM25: {bm25_info}",
                f"   Semantic: {sem_info}",
                f"   Contributions: {', '.join(contrib_parts)}",
            ]
        )

    lines.extend(
        [
            "",
            (
                f"Timing: bm25={response.bm25_time_ms:.2f} ms, "
                f"semantic={response.semantic_time_ms:.2f} ms, "
                f"fusion={response.fusion_time_ms:.3f} ms, "
                f"total={response.execution_time_ms:.2f} ms"
            ),
        ]
    )
    return "\n".join(lines)
