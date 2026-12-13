"""Persistence and compatibility validation for FAISS vector indexes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss

from src.vector_store.faiss_index import FaissVectorIndex, VectorStoreError

VECTOR_INDEX_FORMAT_VERSION = "1.0"
EXPECTED_INDEX_TYPE = "IndexFlatIP"
EXPECTED_METRIC = "cosine_inner_product"


def save_vector_index(
    vector_index: FaissVectorIndex,
    index_path: Path,
    metadata_path: Path,
    *,
    model_name: str,
    model_revision: str = "unknown",
    force: bool = False,
) -> tuple[int, int]:
    """Persist FAISS index (.faiss) and document-ID mapping metadata (.json)."""
    if (index_path.exists() or metadata_path.exists()) and not force:
        raise FileExistsError(
            f"Vector index artifacts already exist ({index_path} / {metadata_path}). "
            "Pass force=True (or --force) to overwrite."
        )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    faiss.write_index(vector_index.raw_index, str(index_path))

    metadata = {
        "format_version": VECTOR_INDEX_FORMAT_VERSION,
        "index_type": EXPECTED_INDEX_TYPE,
        "metric": EXPECTED_METRIC,
        "model_name": model_name,
        "model_revision": model_revision,
        "embedding_dim": vector_index.dimension,
        "num_vectors": vector_index.size,
        "documents": [
            {
                "vector_id": vid,
                "doc_id": doc_id,
                "category": category,
            }
            for vid, (doc_id, category) in enumerate(
                zip(vector_index.doc_ids, vector_index.categories, strict=True)
            )
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return index_path.stat().st_size, metadata_path.stat().st_size


def load_vector_index(
    index_path: Path,
    metadata_path: Path,
    *,
    expected_model_name: str | None = None,
    expected_dim: int | None = None,
) -> tuple[FaissVectorIndex, dict[str, Any]]:
    """Load and validate a persisted FAISS index and its document mapping."""
    if not index_path.is_file():
        raise FileNotFoundError(f"FAISS index file not found: {index_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"FAISS metadata file not found: {metadata_path}")

    try:
        metadata: Any = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise VectorStoreError(
            f"Failed to parse FAISS metadata {metadata_path}: {exc}"
        ) from exc

    if not isinstance(metadata, dict):
        raise VectorStoreError("FAISS metadata root must be a JSON object.")
    if metadata.get("format_version") != VECTOR_INDEX_FORMAT_VERSION:
        raise VectorStoreError(
            f"Incompatible FAISS metadata format_version: {metadata.get('format_version')!r}."
        )
    if metadata.get("index_type") != EXPECTED_INDEX_TYPE:
        raise VectorStoreError(
            f"Unsupported FAISS index_type: {metadata.get('index_type')!r}."
        )
    if metadata.get("metric") != EXPECTED_METRIC:
        raise VectorStoreError(
            f"Unsupported FAISS similarity metric: {metadata.get('metric')!r}."
        )

    model_name = metadata.get("model_name")
    embedding_dim = metadata.get("embedding_dim")
    num_vectors = metadata.get("num_vectors")
    documents = metadata.get("documents")

    if not isinstance(model_name, str) or not model_name.strip():
        raise VectorStoreError("Invalid 'model_name' in FAISS metadata.")
    if expected_model_name is not None and model_name != expected_model_name:
        raise VectorStoreError(
            f"Model compatibility mismatch: expected {expected_model_name!r}, "
            f"found {model_name!r}."
        )
    if not isinstance(embedding_dim, int) or embedding_dim < 1:
        raise VectorStoreError("Invalid 'embedding_dim' in FAISS metadata.")
    if expected_dim is not None and embedding_dim != expected_dim:
        raise VectorStoreError(
            f"Dimension compatibility mismatch: expected {expected_dim}, found {embedding_dim}."
        )
    if not isinstance(num_vectors, int) or num_vectors < 0:
        raise VectorStoreError("Invalid 'num_vectors' in FAISS metadata.")
    if not isinstance(documents, list) or len(documents) != num_vectors:
        raise VectorStoreError(
            "FAISS metadata 'documents' length does not match 'num_vectors'."
        )

    doc_ids: list[str] = []
    categories: list[str | None] = []
    for expected_vid, entry in enumerate(documents):
        if not isinstance(entry, dict):
            raise VectorStoreError(f"Invalid document entry at index {expected_vid}.")
        if entry.get("vector_id") != expected_vid:
            raise VectorStoreError(
                f"Non-sequential vector_id at index {expected_vid}: {entry.get('vector_id')!r}."
            )
        doc_id = entry.get("doc_id")
        category = entry.get("category")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise VectorStoreError(f"Invalid doc_id at vector_id {expected_vid}.")
        if category is not None and not isinstance(category, str):
            raise VectorStoreError(f"Invalid category for {doc_id!r}.")
        doc_ids.append(doc_id)
        categories.append(category)

    try:
        raw_index = faiss.read_index(str(index_path))
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to read FAISS binary index from {index_path}: {exc}"
        ) from exc

    if raw_index.d != embedding_dim:
        raise VectorStoreError(
            f"FAISS binary dimension ({raw_index.d}) does not match metadata ({embedding_dim})."
        )
    if raw_index.ntotal != num_vectors:
        raise VectorStoreError(
            f"FAISS vector count ({raw_index.ntotal}) does not match metadata ({num_vectors})."
        )

    vector_index = FaissVectorIndex(
        dimension=embedding_dim,
        faiss_index=raw_index,
        doc_ids=doc_ids,
        categories=categories,
    )
    return vector_index, metadata
