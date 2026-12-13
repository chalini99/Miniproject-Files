"""Batch document embedding generation and persistence for MINISEARCH AI."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.embeddings.embedding_model import EmbeddingEncoder, l2_normalize_vectors

EMBEDDING_FORMAT_VERSION = "1.0"


class EmbeddingArtifactError(ValueError):
    """Raised when embedding inputs or persisted embedding artifacts are invalid."""


@dataclass(frozen=True)
class DocumentTextItem:
    """Validated document text entry read from processed_documents.jsonl."""

    doc_id: str
    category: str | None
    text: str


@dataclass(frozen=True)
class EmbeddedCorpus:
    """In-memory representation of generated or loaded document embeddings."""

    doc_ids: tuple[str, ...]
    categories: tuple[str | None, ...]
    embeddings: np.ndarray
    model_name: str
    model_revision: str
    embedding_dim: int
    text_field: str
    normalized: bool
    generation_time_seconds: float = 0.0


def load_processed_documents(
    jsonl_path: Path,
    *,
    text_field: str = "normalized_text",
) -> list[DocumentTextItem]:
    """Read processed_documents.jsonl in deterministic order without modifying it."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Processed corpus not found: {jsonl_path}")

    items: list[DocumentTextItem] = []
    seen_ids: set[str] = set()

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                raise EmbeddingArtifactError(
                    f"Empty JSONL line at line {line_num} in {jsonl_path}."
                )
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise EmbeddingArtifactError(
                    f"Malformed JSON at line {line_num}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise EmbeddingArtifactError(
                    f"Expected JSON object at line {line_num}."
                )

            doc_id = record.get("doc_id")
            category = record.get("category")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise EmbeddingArtifactError(f"Invalid doc_id at line {line_num}.")
            if doc_id in seen_ids:
                raise EmbeddingArtifactError(
                    f"Duplicate doc_id {doc_id!r} at line {line_num}."
                )
            if category is not None and not isinstance(category, str):
                raise EmbeddingArtifactError(
                    f"Invalid category for {doc_id!r} at line {line_num}."
                )

            raw_text = record.get(text_field)
            if isinstance(raw_text, str) and raw_text.strip():
                text = raw_text
            elif isinstance(record.get("tokens"), list):
                text = " ".join(str(tok) for tok in record["tokens"] if tok)
            elif isinstance(raw_text, str):
                text = raw_text
            else:
                text = ""

            seen_ids.add(doc_id)
            items.append(DocumentTextItem(doc_id=doc_id, category=category, text=text))

    if not items:
        raise EmbeddingArtifactError(f"No documents found in {jsonl_path}.")
    return items


def generate_document_embeddings(
    jsonl_path: Path,
    model: EmbeddingEncoder,
    *,
    batch_size: int = 32,
    text_field: str = "normalized_text",
    normalize: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
) -> EmbeddedCorpus:
    """Generate normalized float32 embeddings in batches for all documents."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    docs = load_processed_documents(jsonl_path, text_field=text_field)
    total = len(docs)
    expected_dim = model.embedding_dimension

    start = time.perf_counter()
    batches: list[np.ndarray] = []

    for offset in range(0, total, batch_size):
        chunk = docs[offset : offset + batch_size]
        texts = [item.text for item in chunk]
        batch_vecs = model.encode_documents(texts, batch_size=batch_size)
        arr = np.asarray(batch_vecs, dtype=np.float32)

        if arr.ndim != 2 or arr.shape != (len(chunk), expected_dim):
            raise EmbeddingArtifactError(
                f"Batch embedding shape mismatch: expected ({len(chunk)}, {expected_dim}), "
                f"got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise EmbeddingArtifactError(
                f"Non-finite values found in batch starting at index {offset}."
            )
        if normalize:
            arr = l2_normalize_vectors(arr)

        batches.append(arr)
        if progress_callback is not None:
            progress_callback(min(offset + len(chunk), total), total)

    all_embeddings = np.vstack(batches).astype(np.float32)
    elapsed = time.perf_counter() - start

    if all_embeddings.shape != (total, expected_dim):
        raise EmbeddingArtifactError(
            f"Final embedding matrix shape mismatch: {all_embeddings.shape}."
        )

    return EmbeddedCorpus(
        doc_ids=tuple(item.doc_id for item in docs),
        categories=tuple(item.category for item in docs),
        embeddings=all_embeddings,
        model_name=model.model_name,
        model_revision=model.model_revision,
        embedding_dim=expected_dim,
        text_field=text_field,
        normalized=normalize,
        generation_time_seconds=elapsed,
    )


def save_embeddings(
    corpus: EmbeddedCorpus,
    embeddings_path: Path,
    metadata_path: Path,
    *,
    force: bool = False,
) -> tuple[int, int]:
    """Persist embedding matrix (.npy) and document mapping metadata (.json)."""
    if (embeddings_path.exists() or metadata_path.exists()) and not force:
        raise FileExistsError(
            f"Embedding artifacts already exist ({embeddings_path} / {metadata_path}). "
            "Pass force=True (or --force) to overwrite."
        )

    if corpus.embeddings.ndim != 2:
        raise EmbeddingArtifactError("corpus.embeddings must be a 2D array.")
    if corpus.embeddings.shape != (len(corpus.doc_ids), corpus.embedding_dim):
        raise EmbeddingArtifactError("Embedding matrix shape does not match doc_ids.")

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    np.save(embeddings_path, np.asarray(corpus.embeddings, dtype=np.float32))

    metadata = {
        "format_version": EMBEDDING_FORMAT_VERSION,
        "model_name": corpus.model_name,
        "model_revision": corpus.model_revision,
        "embedding_dim": corpus.embedding_dim,
        "num_documents": len(corpus.doc_ids),
        "text_field": corpus.text_field,
        "normalized": corpus.normalized,
        "documents": [
            {
                "vector_id": idx,
                "doc_id": doc_id,
                "category": category,
            }
            for idx, (doc_id, category) in enumerate(
                zip(corpus.doc_ids, corpus.categories, strict=True)
            )
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return embeddings_path.stat().st_size, metadata_path.stat().st_size


def load_embeddings(
    embeddings_path: Path,
    metadata_path: Path,
    *,
    expected_model_name: str | None = None,
) -> EmbeddedCorpus:
    """Load and validate persisted document embeddings and metadata."""
    if not embeddings_path.is_file():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Embedding metadata file not found: {metadata_path}")

    try:
        metadata: Any = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EmbeddingArtifactError(
            f"Failed to parse embedding metadata {metadata_path}: {exc}"
        ) from exc

    if not isinstance(metadata, dict):
        raise EmbeddingArtifactError("Embedding metadata root must be a JSON object.")
    if metadata.get("format_version") != EMBEDDING_FORMAT_VERSION:
        raise EmbeddingArtifactError(
            f"Incompatible embedding metadata format_version: {metadata.get('format_version')!r}."
        )

    model_name = metadata.get("model_name")
    model_revision = metadata.get("model_revision", "unknown")
    embedding_dim = metadata.get("embedding_dim")
    num_documents = metadata.get("num_documents")
    text_field = metadata.get("text_field", "normalized_text")
    normalized = metadata.get("normalized", True)
    documents = metadata.get("documents")

    if not isinstance(model_name, str) or not model_name:
        raise EmbeddingArtifactError("Invalid 'model_name' in embedding metadata.")
    if expected_model_name is not None and model_name != expected_model_name:
        raise EmbeddingArtifactError(
            f"Model mismatch: expected {expected_model_name!r}, found {model_name!r}."
        )
    if not isinstance(embedding_dim, int) or embedding_dim < 1:
        raise EmbeddingArtifactError("Invalid 'embedding_dim' in embedding metadata.")
    if not isinstance(num_documents, int) or num_documents < 1:
        raise EmbeddingArtifactError("Invalid 'num_documents' in embedding metadata.")
    if not isinstance(documents, list) or len(documents) != num_documents:
        raise EmbeddingArtifactError(
            "Embedding metadata 'documents' length does not match 'num_documents'."
        )

    doc_ids: list[str] = []
    categories: list[str | None] = []
    seen_ids: set[str] = set()
    for expected_vid, entry in enumerate(documents):
        if not isinstance(entry, dict):
            raise EmbeddingArtifactError(f"Invalid document mapping at index {expected_vid}.")
        vid = entry.get("vector_id")
        doc_id = entry.get("doc_id")
        category = entry.get("category")
        if vid != expected_vid:
            raise EmbeddingArtifactError(
                f"Non-sequential vector_id at index {expected_vid}: got {vid!r}."
            )
        if not isinstance(doc_id, str) or not doc_id.strip() or doc_id in seen_ids:
            raise EmbeddingArtifactError(f"Invalid or duplicate doc_id: {doc_id!r}.")
        if category is not None and not isinstance(category, str):
            raise EmbeddingArtifactError(f"Invalid category for {doc_id!r}.")
        seen_ids.add(doc_id)
        doc_ids.append(doc_id)
        categories.append(category)

    try:
        arr = np.load(embeddings_path, allow_pickle=False)
    except Exception as exc:
        raise EmbeddingArtifactError(
            f"Failed to load numpy embeddings from {embeddings_path}: {exc}"
        ) from exc

    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape != (num_documents, embedding_dim):
        raise EmbeddingArtifactError(
            f"Embeddings array shape {arr.shape} does not match metadata "
            f"({num_documents}, {embedding_dim})."
        )
    if not np.all(np.isfinite(arr)):
        raise EmbeddingArtifactError("Loaded embeddings contain NaN or infinite values.")

    return EmbeddedCorpus(
        doc_ids=tuple(doc_ids),
        categories=tuple(categories),
        embeddings=arr,
        model_name=model_name,
        model_revision=str(model_revision),
        embedding_dim=embedding_dim,
        text_field=str(text_field),
        normalized=bool(normalized),
    )


def validate_existing_embeddings(
    embeddings_path: Path,
    metadata_path: Path,
    *,
    expected_model_name: str | None = None,
    expected_doc_count: int | None = None,
) -> tuple[bool, str]:
    """Return ``(is_valid, message)`` for existing persisted embedding artifacts."""
    try:
        corpus = load_embeddings(
            embeddings_path,
            metadata_path,
            expected_model_name=expected_model_name,
        )
    except (FileNotFoundError, EmbeddingArtifactError) as exc:
        return False, str(exc)

    if expected_doc_count is not None and len(corpus.doc_ids) != expected_doc_count:
        return (
            False,
            f"Expected {expected_doc_count} documents, found {len(corpus.doc_ids)}.",
        )

    return (
        True,
        f"Valid embeddings for {len(corpus.doc_ids)} documents (dim={corpus.embedding_dim}, model={corpus.model_name}).",
    )
