"""Index Builder that constructs an InvertedIndex from processed JSONL documents."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from src.indexing.inverted_index import InvertedIndex

REQUIRED_JSONL_FIELDS: tuple[str, ...] = ("doc_id", "category", "filtered_tokens")


class IndexBuildError(ValueError):
    """Raised when input JSONL records are missing or malformed during indexing."""


@dataclass(frozen=True)
class IndexBuildSummary:
    """Result summary returned after building an InvertedIndex."""

    index: InvertedIndex
    documents_processed: int
    vocabulary_size: int
    total_postings: int
    categories_count: int
    build_time_seconds: float


def _parse_and_validate_record(
    raw_line: str,
    line_number: int,
) -> tuple[str, str, list[str]]:
    """Parse one JSONL line and validate required fields and types."""
    try:
        record = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise IndexBuildError(
            f"Malformed JSON at line {line_number}: {exc}"
        ) from exc

    if not isinstance(record, dict):
        raise IndexBuildError(
            f"Expected JSON object at line {line_number}, got {type(record).__name__}."
        )

    missing = [field for field in REQUIRED_JSONL_FIELDS if field not in record]
    if missing:
        raise IndexBuildError(
            f"Missing required field(s) {missing} at line {line_number}."
        )

    doc_id = record["doc_id"]
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise IndexBuildError(
            f"Invalid 'doc_id' at line {line_number}: expected non-empty string."
        )

    category = record["category"]
    if not isinstance(category, str) or not category.strip():
        raise IndexBuildError(
            f"Invalid 'category' at line {line_number} (doc_id={doc_id!r}): "
            "expected non-empty string."
        )

    tokens = record["filtered_tokens"]
    if not isinstance(tokens, list) or not all(
        isinstance(token, str) for token in tokens
    ):
        raise IndexBuildError(
            f"Invalid 'filtered_tokens' at line {line_number} (doc_id={doc_id!r}): "
            "expected list of strings."
        )

    return doc_id, category, tokens


def build_index_from_jsonl(
    jsonl_path: Path,
    *,
    initial_capacity: int = 2048,
    progress_interval: int = 200,
    progress_callback: Callable[[int], None] | None = None,
) -> IndexBuildSummary:
    """Stream processed JSONL records one at a time and construct an InvertedIndex.

    Args:
        jsonl_path: Path to ``processed_documents.jsonl``.
        initial_capacity: Initial bucket capacity for the underlying HashMap.
        progress_interval: Interval at which ``progress_callback`` is invoked.
        progress_callback: Optional callback receiving cumulative document count.

    Returns:
        ``IndexBuildSummary`` containing the constructed index and build metrics.

    Raises:
        FileNotFoundError: If ``jsonl_path`` does not exist.
        IndexBuildError: If the file is empty, malformed, has missing fields,
            or contains duplicate ``doc_id`` entries.
    """
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Processed dataset file not found: {jsonl_path}")

    start_time = time.perf_counter()
    index = InvertedIndex(initial_capacity=initial_capacity)
    categories: set[str] = set()
    documents_processed = 0

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise IndexBuildError(
                    f"Encountered empty/blank JSONL line at line {line_number}."
                )

            doc_id, category, tokens = _parse_and_validate_record(
                stripped, line_number
            )

            if index.contains_document(doc_id):
                raise IndexBuildError(
                    f"Duplicate doc_id {doc_id!r} encountered at line {line_number}."
                )

            index.add_document(doc_id=doc_id, tokens=tokens, category=category)
            categories.add(category)
            documents_processed += 1

            if (
                progress_callback is not None
                and progress_interval > 0
                and documents_processed % progress_interval == 0
            ):
                progress_callback(documents_processed)

    if documents_processed == 0:
        raise IndexBuildError(f"No document records found in {jsonl_path}.")

    if (
        progress_callback is not None
        and (progress_interval <= 0 or documents_processed % progress_interval != 0)
    ):
        progress_callback(documents_processed)

    total_postings = sum(
        index.get_document_frequency(term) for term in index.get_vocabulary()
    )
    elapsed = time.perf_counter() - start_time

    return IndexBuildSummary(
        index=index,
        documents_processed=documents_processed,
        vocabulary_size=index.get_term_count(),
        total_postings=total_postings,
        categories_count=len(categories),
        build_time_seconds=elapsed,
    )
