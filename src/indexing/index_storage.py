"""JSON persistence and validation for InvertedIndex artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.indexing.inverted_index import InvertedIndex

INDEX_FORMAT_VERSION = "1.0"


class IndexStorageError(ValueError):
    """Raised when a serialized index file is corrupted, invalid, or incompatible."""


def serialize_index(index: InvertedIndex) -> dict[str, Any]:
    """Convert an InvertedIndex into a deterministic JSON-serializable payload."""
    documents = [
        {
            "doc_id": record.doc_id,
            "category": record.category,
            "length": record.length,
            "unique_term_count": len(record.unique_terms),
        }
        for record in index.get_all_documents()
    ]

    terms_payload: dict[str, dict[str, Any]] = {}
    total_postings = 0

    for term in index.get_vocabulary():
        postings = index.get_postings(term)
        df = index.get_document_frequency(term)
        total_postings += df
        terms_payload[term] = {
            "document_frequency": df,
            "postings": [
                {
                    "doc_id": posting.doc_id,
                    "term_frequency": posting.term_frequency,
                }
                for posting in postings
            ],
        }

    return {
        "format_version": INDEX_FORMAT_VERSION,
        "index_metadata": {
            "document_count": index.get_document_count(),
            "term_count": index.get_term_count(),
            "total_postings": total_postings,
        },
        "documents": documents,
        "terms": terms_payload,
    }


def save_index(
    index: InvertedIndex,
    output_path: Path,
    *,
    force: bool = False,
) -> int:
    """Serialize ``index`` to UTF-8 JSON on disk and return file size in bytes.

    Raises:
        FileExistsError: If ``output_path`` already exists and ``force`` is False.
    """
    if output_path.exists() and not force:
        raise FileExistsError(
            f"Index file already exists at {output_path}. "
            "Pass force=True (or --force) to overwrite."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_index(index)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    output_path.write_text(serialized + "\n", encoding="utf-8", newline="\n")
    return output_path.stat().st_size


def _validate_loaded_payload(payload: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate structure and schema compatibility of a parsed index JSON object."""
    if not isinstance(payload, dict):
        raise IndexStorageError(
            f"Expected JSON object at root, got {type(payload).__name__}."
        )

    version = payload.get("format_version")
    if version != INDEX_FORMAT_VERSION:
        raise IndexStorageError(
            f"Incompatible or missing index format_version: {version!r} "
            f"(expected {INDEX_FORMAT_VERSION!r})."
        )

    documents = payload.get("documents")
    terms = payload.get("terms")
    if not isinstance(documents, list) or not isinstance(terms, dict):
        raise IndexStorageError(
            "Corrupted index file: 'documents' must be a list and 'terms' must be an object."
        )

    return documents, terms


def load_index(index_path: Path) -> InvertedIndex:
    """Load and validate an InvertedIndex from a UTF-8 JSON file.

    Raises:
        FileNotFoundError: If ``index_path`` does not exist.
        IndexStorageError: If the JSON is malformed, incompatible, or inconsistent.
    """
    if not index_path.is_file():
        raise FileNotFoundError(f"Index file not found: {index_path}")

    try:
        raw_text = index_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexStorageError(f"Failed to parse index file {index_path}: {exc}") from exc

    documents, terms = _validate_loaded_payload(payload)

    doc_categories: dict[str, str | None] = {}
    expected_lengths: dict[str, int] = {}
    expected_unique_counts: dict[str, int] = {}

    for idx, doc_entry in enumerate(documents):
        if not isinstance(doc_entry, dict):
            raise IndexStorageError(f"Invalid document entry at index {idx}.")
        doc_id = doc_entry.get("doc_id")
        category = doc_entry.get("category")
        length = doc_entry.get("length")
        unique_count = doc_entry.get("unique_term_count")

        if not isinstance(doc_id, str) or not doc_id.strip():
            raise IndexStorageError(f"Invalid doc_id in documents[{idx}].")
        if doc_id in doc_categories:
            raise IndexStorageError(f"Duplicate doc_id {doc_id!r} in documents.")
        if category is not None and not isinstance(category, str):
            raise IndexStorageError(f"Invalid category for doc_id {doc_id!r}.")
        if not isinstance(length, int) or isinstance(length, bool) or length < 0:
            raise IndexStorageError(f"Invalid length for doc_id {doc_id!r}.")
        if (
            not isinstance(unique_count, int)
            or isinstance(unique_count, bool)
            or unique_count < 0
        ):
            raise IndexStorageError(
                f"Invalid unique_term_count for doc_id {doc_id!r}."
            )

        doc_categories[doc_id] = category
        expected_lengths[doc_id] = length
        expected_unique_counts[doc_id] = unique_count

    # Rebuild token lists per document from validated postings so InvertedIndex
    # internal HashMaps and document metadata are cleanly reconstructed.
    doc_term_frequencies: dict[str, dict[str, int]] = {doc_id: {} for doc_id in doc_categories}
    total_postings = 0

    for term, term_data in terms.items():
        if not isinstance(term, str) or not term:
            raise IndexStorageError(f"Invalid vocabulary term key: {term!r}.")
        if not isinstance(term_data, dict):
            raise IndexStorageError(f"Invalid payload for term {term!r}.")

        df = term_data.get("document_frequency")
        postings = term_data.get("postings")
        if not isinstance(df, int) or isinstance(df, bool) or df < 1:
            raise IndexStorageError(
                f"Invalid document_frequency for term {term!r}: {df!r}."
            )
        if not isinstance(postings, list) or len(postings) != df:
            raise IndexStorageError(
                f"Document frequency mismatch for term {term!r}: "
                f"df={df}, postings_len={len(postings) if isinstance(postings, list) else 'N/A'}."
            )

        seen_in_term: set[str] = set()
        for posting in postings:
            if not isinstance(posting, dict):
                raise IndexStorageError(f"Invalid posting object for term {term!r}.")
            p_doc_id = posting.get("doc_id")
            tf = posting.get("term_frequency")
            if not isinstance(p_doc_id, str) or p_doc_id not in doc_categories:
                raise IndexStorageError(
                    f"Posting references unknown doc_id {p_doc_id!r} for term {term!r}."
                )
            if p_doc_id in seen_in_term:
                raise IndexStorageError(
                    f"Duplicate posting for doc_id {p_doc_id!r} under term {term!r}."
                )
            if not isinstance(tf, int) or isinstance(tf, bool) or tf < 1:
                raise IndexStorageError(
                    f"Invalid term_frequency {tf!r} for ({term!r}, {p_doc_id!r})."
                )
            seen_in_term.add(p_doc_id)
            doc_term_frequencies[p_doc_id][term] = tf
            total_postings += 1

    index = InvertedIndex(initial_capacity=max(256, len(terms) * 2))
    for doc_id in sorted(doc_categories):
        tf_map = doc_term_frequencies[doc_id]
        reconstructed_tokens: list[str] = []
        for term in sorted(tf_map):
            reconstructed_tokens.extend([term] * tf_map[term])
        index.add_document(
            doc_id=doc_id,
            tokens=reconstructed_tokens,
            category=doc_categories[doc_id],
        )

        record = index.get_document_record(doc_id)
        if record is None or record.length != expected_lengths[doc_id]:
            raise IndexStorageError(
                f"Document length integrity check failed for {doc_id!r}."
            )
        if len(record.unique_terms) != expected_unique_counts[doc_id]:
            raise IndexStorageError(
                f"Unique term count integrity check failed for {doc_id!r}."
            )

    metadata = payload.get("index_metadata")
    if isinstance(metadata, dict):
        if metadata.get("document_count") != index.get_document_count():
            raise IndexStorageError("index_metadata.document_count mismatch.")
        if metadata.get("term_count") != index.get_term_count():
            raise IndexStorageError("index_metadata.term_count mismatch.")
        if metadata.get("total_postings") != total_postings:
            raise IndexStorageError("index_metadata.total_postings mismatch.")

    return index


def compare_indexes(left: InvertedIndex, right: InvertedIndex) -> tuple[bool, list[str]]:
    """Compare two InvertedIndex instances for exact structural equivalence."""
    differences: list[str] = []

    if left.get_document_count() != right.get_document_count():
        differences.append(
            f"Document count mismatch: {left.get_document_count()} != {right.get_document_count()}"
        )
    if left.get_term_count() != right.get_term_count():
        differences.append(
            f"Term count mismatch: {left.get_term_count()} != {right.get_term_count()}"
        )

    left_docs = left.get_all_documents()
    right_docs = right.get_all_documents()
    if left_docs != right_docs:
        differences.append("Document records do not match exactly.")

    left_vocab = left.get_vocabulary()
    right_vocab = right.get_vocabulary()
    if left_vocab != right_vocab:
        differences.append("Vocabularies do not match.")
    else:
        for term in left_vocab:
            if left.get_document_frequency(term) != right.get_document_frequency(term):
                differences.append(f"DF mismatch for term {term!r}.")
                break
            if left.get_postings(term) != right.get_postings(term):
                differences.append(f"Postings mismatch for term {term!r}.")
                break

    return len(differences) == 0, differences
