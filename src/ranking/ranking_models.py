"""Typed data models for TF-IDF and BM25 lexical ranking."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from src.search.keyword_search import SearchMode


class RankingMethod(StrEnum):
    """Supported lexical relevance ranking algorithms."""

    TFIDF = "tfidf"
    BM25 = "bm25"

    @classmethod
    def parse(cls, value: str | RankingMethod) -> RankingMethod:
        """Parse a case-insensitive ranking method string."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(
                f"Ranking method must be str or RankingMethod, got {type(value).__name__}."
            )
        normalized = value.strip().lower()
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported ranking method {value!r}. Expected 'tfidf' or 'bm25'."
            ) from exc


@dataclass(frozen=True)
class TermContribution:
    """Relevance score contribution from a single matched query term."""

    term: str
    term_frequency: int
    idf: float
    score: float


@dataclass(frozen=True)
class RankedDocument:
    """Single ranked document returned by the ranking engine."""

    doc_id: str
    category: str | None
    score: float
    matched_terms: tuple[str, ...]
    term_contributions: tuple[TermContribution, ...]
    original_query: str


@dataclass(frozen=True)
class RankingResult:
    """Complete ranked search response including query metadata and ordered results."""

    original_query: str
    normalized_query: str
    query_terms: tuple[str, ...]
    method: RankingMethod
    mode: SearchMode
    total_results: int
    results: tuple[RankedDocument, ...]


def format_ranking_result(result: RankingResult) -> str:
    """Format a ``RankingResult`` into a clean, readable terminal display."""
    lines = [
        "MINISEARCH AI",
        f"Query: {result.original_query}",
        f"Mode: {result.mode.value}",
        f"Ranking: {result.method.value}",
        "",
        f"Results found: {result.total_results}",
    ]

    if result.total_results == 0:
        lines.append("")
        if not result.query_terms:
            lines.append(
                "No matching documents found (query produced no searchable terms)."
            )
        else:
            lines.append("No matching documents found.")
        return "\n".join(lines)

    for rank, item in enumerate(result.results, start=1):
        category_display = item.category if item.category is not None else "unknown"
        matched_display = ", ".join(item.matched_terms)
        lines.extend(
            [
                "",
                f"{rank}. Document: {item.doc_id}",
                f"   Category: {category_display}",
                f"   Score ({result.method.value}): {item.score:.6f}",
                f"   Matched terms: {matched_display}",
            ]
        )

    if len(result.results) < result.total_results:
        lines.extend(
            [
                "",
                f"(Showing top {len(result.results)} of {result.total_results} matching documents.)",
            ]
        )

    return "\n".join(lines)
