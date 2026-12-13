"""Human-readable formatting utilities for keyword search responses."""

from __future__ import annotations

from src.search.keyword_search import SearchResponse


def format_search_response(response: SearchResponse) -> str:
    """Format a ``SearchResponse`` into a clear, readable terminal display."""
    header_lines = [
        "MINISEARCH AI",
        f"Query: {response.original_query}",
        f"Mode: {response.mode.value}",
        "",
        f"Results found: {response.total_results}",
    ]

    if response.total_results == 0:
        if not response.query_terms:
            header_lines.append("")
            header_lines.append(
                "No matching documents found (query produced no searchable terms)."
            )
        else:
            header_lines.append("")
            header_lines.append("No matching documents found.")
        return "\n".join(header_lines)

    lines = list(header_lines)
    for rank, item in enumerate(response.results, start=1):
        category_display = item.category if item.category is not None else "unknown"
        matched_display = ", ".join(item.matched_terms)
        lines.extend(
            [
                "",
                f"{rank}. Document: {item.doc_id}",
                f"   Category: {category_display}",
                f"   Matched terms: {matched_display}",
                f"   Total term frequency: {item.total_term_frequency}",
            ]
        )

    if len(response.results) < response.total_results:
        lines.extend(
            [
                "",
                f"(Showing top {len(response.results)} of {response.total_results} matching documents.)",
            ]
        )

    return "\n".join(lines)
