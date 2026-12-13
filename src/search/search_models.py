"""Standardized request, response, explanation, and formatting models for unified search."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from src.search.keyword_search import SearchMode

if TYPE_CHECKING:
    from src.ranking.ranking_models import TermContribution


class UnifiedRankingMethod(StrEnum):
    """Supported ranking options exposed by the unified search interface."""

    NONE = "none"
    TFIDF = "tfidf"
    BM25 = "bm25"

    @classmethod
    def parse(cls, value: str | UnifiedRankingMethod) -> UnifiedRankingMethod:
        """Parse a case-insensitive ranking option into ``UnifiedRankingMethod``."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(
                f"Ranking method must be str or UnifiedRankingMethod, got {type(value).__name__}."
            )
        normalized = value.strip().lower()
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported ranking method {value!r}. Expected 'none', 'tfidf', or 'bm25'."
            ) from exc


@dataclass(frozen=True)
class SearchRequest:
    """Validated search request accepted by ``UnifiedSearchService``."""

    query: str | None
    mode: SearchMode | str = SearchMode.OR
    ranking: UnifiedRankingMethod | str = UnifiedRankingMethod.NONE
    limit: int | None = None

    def __post_init__(self) -> None:
        if self.query is not None and not isinstance(self.query, str):
            raise TypeError(
                f"query must be str or None, got {type(self.query).__name__}."
            )

        parsed_mode = SearchMode.parse(self.mode)
        parsed_ranking = UnifiedRankingMethod.parse(self.ranking)

        if self.limit is not None:
            if isinstance(self.limit, bool) or not isinstance(self.limit, int):
                raise TypeError(
                    f"limit must be an integer or None, got {type(self.limit).__name__}."
                )
            if self.limit < 1:
                raise ValueError("limit must be at least 1 when specified.")

        object.__setattr__(self, "mode", parsed_mode)
        object.__setattr__(self, "ranking", parsed_ranking)


@dataclass(frozen=True)
class ScoreExplanation:
    """Transparent metadata describing how a document was matched or scored."""

    algorithm: str
    formula_summary: str
    term_details: tuple[TermContribution, ...]
    parameters: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class UnifiedSearchItem:
    """Standardized single-document entry returned by unified search."""

    doc_id: str
    category: str | None
    matched_terms: tuple[str, ...]
    term_frequencies: tuple[tuple[str, int], ...]
    total_term_frequency: int
    score: float | None
    explanation: ScoreExplanation


@dataclass(frozen=True)
class UnifiedSearchResponse:
    """Standardized response returned by ``UnifiedSearchService``."""

    original_query: str
    normalized_query: str
    processed_terms: tuple[str, ...]
    mode: SearchMode
    ranking: UnifiedRankingMethod
    total_matches: int
    results: tuple[UnifiedSearchItem, ...]
    execution_time_ms: float
    explanation_summary: str


def format_unified_search_response(response: UnifiedSearchResponse) -> str:
    """Format a ``UnifiedSearchResponse`` preserving CLI backward compatibility."""
    lines = [
        "MINISEARCH AI",
        f"Query: {response.original_query}",
        f"Mode: {response.mode.value}",
    ]
    if response.ranking is not UnifiedRankingMethod.NONE:
        lines.append(f"Ranking: {response.ranking.value}")

    lines.extend(["", f"Results found: {response.total_matches}"])

    if response.total_matches == 0:
        lines.append("")
        if not response.processed_terms:
            lines.append(
                "No matching documents found (query produced no searchable terms)."
            )
        else:
            lines.append("No matching documents found.")
        return "\n".join(lines)

    for rank, item in enumerate(response.results, start=1):
        category_display = item.category if item.category is not None else "unknown"
        matched_display = ", ".join(item.matched_terms)
        lines.append("")
        lines.append(f"{rank}. Document: {item.doc_id}")
        lines.append(f"   Category: {category_display}")
        if response.ranking is not UnifiedRankingMethod.NONE and item.score is not None:
            lines.append(f"   Score ({response.ranking.value}): {item.score:.6f}")
        lines.append(f"   Matched terms: {matched_display}")
        if response.ranking is UnifiedRankingMethod.NONE:
            lines.append(f"   Total term frequency: {item.total_term_frequency}")

    if len(response.results) < response.total_matches:
        lines.extend(
            [
                "",
                f"(Showing top {len(response.results)} of {response.total_matches} matching documents.)",
            ]
        )

    return "\n".join(lines)
