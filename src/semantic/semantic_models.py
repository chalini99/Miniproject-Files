"""Typed result and response models for Phase 7 semantic search."""

from __future__ import annotations

from dataclasses import dataclass

SEMANTIC_RETRIEVAL_METHOD = "semantic_faiss_flat_ip"


@dataclass(frozen=True)
class SemanticSearchResult:
    """Single document result returned by ``SemanticSearchService``."""

    doc_id: str
    category: str | None
    score: float
    rank: int
    retrieval_method: str
    original_query: str


@dataclass(frozen=True)
class SemanticSearchResponse:
    """Structured response returned by ``SemanticSearchService``."""

    original_query: str
    model_name: str
    retrieval_method: str
    total_indexed: int
    top_k: int
    results: tuple[SemanticSearchResult, ...]
    query_embedding_time_ms: float
    vector_search_time_ms: float
    execution_time_ms: float
    normalization_time_ms: float = 0.0
    model_initialization_time_ms: float = 0.0


def format_semantic_response(response: SemanticSearchResponse) -> str:
    """Format a ``SemanticSearchResponse`` into a clear terminal output."""
    lines = [
        "MINISEARCH AI (Semantic Search)",
        f"Query: {response.original_query}",
        f"Model: {response.model_name}",
        f"Method: {response.retrieval_method}",
        f"Top-K: {response.top_k} (Indexed: {response.total_indexed})",
        "",
        f"Results returned: {len(response.results)}",
    ]

    if not response.results:
        lines.append("")
        if not response.original_query.strip():
            lines.append("No results returned (empty query).")
        else:
            lines.append("No matching documents found.")
        return "\n".join(lines)

    for item in response.results:
        category_display = item.category if item.category is not None else "unknown"
        lines.extend(
            [
                "",
                f"{item.rank}. Document: {item.doc_id}",
                f"   Category: {category_display}",
                f"   Similarity score (cosine): {item.score:.6f}",
            ]
        )

    lines.extend(
        [
            "",
            (
                f"Timing: embed={response.query_embedding_time_ms:.2f} ms, "
                f"faiss_search={response.vector_search_time_ms:.2f} ms, "
                f"total={response.execution_time_ms:.2f} ms"
            ),
        ]
    )
    return "\n".join(lines)
