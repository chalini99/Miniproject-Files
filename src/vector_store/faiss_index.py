"""FAISS IndexFlatIP wrapper for exact cosine similarity search."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import faiss
import numpy as np

from src.embeddings.embedding_model import l2_normalize_vectors


class VectorStoreError(ValueError):
    """Raised when FAISS vector inputs, mappings, or persisted files are invalid."""


@dataclass(frozen=True)
class VectorSearchMatch:
    """Single nearest-neighbor match returned by ``FaissVectorIndex``."""

    doc_id: str
    category: str | None
    score: float
    rank: int
    vector_id: int


class FaissVectorIndex:
    """FAISS ``IndexFlatIP`` index with deterministic vector-ID to document-ID mapping."""

    def __init__(
        self,
        dimension: int,
        *,
        faiss_index: faiss.Index | None = None,
        doc_ids: Sequence[str] | None = None,
        categories: Sequence[str | None] | None = None,
    ) -> None:
        if dimension < 1:
            raise ValueError("dimension must be at least 1.")

        self._dimension = int(dimension)
        self._index: faiss.Index = (
            faiss_index if faiss_index is not None else faiss.IndexFlatIP(self._dimension)
        )
        if self._index.d != self._dimension:
            raise VectorStoreError(
                f"FAISS index dimension {self._index.d} does not match {self._dimension}."
            )

        self._doc_ids: list[str] = []
        self._categories: list[str | None] = []
        self._doc_id_to_vid: dict[str, int] = {}

        if doc_ids is not None:
            cats = (
                list(categories)
                if categories is not None
                else [None] * len(doc_ids)
            )
            if len(cats) != len(doc_ids):
                raise VectorStoreError("doc_ids and categories length mismatch.")
            if len(doc_ids) != self._index.ntotal:
                raise VectorStoreError(
                    f"Mapping length ({len(doc_ids)}) does not match FAISS ntotal ({self._index.ntotal})."
                )
            for vid, (doc_id, cat) in enumerate(zip(doc_ids, cats, strict=True)):
                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise VectorStoreError(f"Invalid doc_id at vector_id {vid}: {doc_id!r}.")
                if doc_id in self._doc_id_to_vid:
                    raise VectorStoreError(f"Duplicate doc_id in mapping: {doc_id!r}.")
                self._doc_ids.append(doc_id)
                self._categories.append(cat)
                self._doc_id_to_vid[doc_id] = vid

    @property
    def dimension(self) -> int:
        """Return vector embedding dimension."""
        return self._dimension

    @property
    def size(self) -> int:
        """Return number of indexed vectors."""
        return int(self._index.ntotal)

    @property
    def doc_ids(self) -> tuple[str, ...]:
        """Return ordered document IDs aligned with FAISS vector IDs."""
        return tuple(self._doc_ids)

    @property
    def categories(self) -> tuple[str | None, ...]:
        """Return ordered document categories aligned with FAISS vector IDs."""
        return tuple(self._categories)

    @property
    def raw_index(self) -> faiss.Index:
        """Return underlying FAISS index instance."""
        return self._index

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        doc_ids: Sequence[str],
        categories: Sequence[str | None] | None = None,
    ) -> None:
        """Normalize and add document embeddings alongside stable doc_ids."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise VectorStoreError(f"Embeddings must be 2D, got {arr.ndim}D.")
        if arr.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Embedding dimension {arr.shape[1]} does not match index dimension {self._dimension}."
            )
        if len(doc_ids) != arr.shape[0]:
            raise VectorStoreError(
                f"doc_ids length ({len(doc_ids)}) does not match embedding count ({arr.shape[0]})."
            )

        cats = list(categories) if categories is not None else [None] * len(doc_ids)
        if len(cats) != len(doc_ids):
            raise VectorStoreError(
                f"categories length ({len(cats)}) does not match doc_ids ({len(doc_ids)})."
            )

        for doc_id in doc_ids:
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise VectorStoreError(f"Invalid doc_id: {doc_id!r}.")
            if doc_id in self._doc_id_to_vid:
                raise VectorStoreError(f"Duplicate doc_id {doc_id!r} cannot be indexed.")

        if arr.shape[0] == 0:
            return

        normalized = np.ascontiguousarray(l2_normalize_vectors(arr), dtype=np.float32)
        start_vid = len(self._doc_ids)
        self._index.add(normalized)

        for offset, (doc_id, category) in enumerate(zip(doc_ids, cats, strict=True)):
            self._doc_ids.append(doc_id)
            self._categories.append(category)
            self._doc_id_to_vid[doc_id] = start_vid + offset

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int = 5,
    ) -> list[VectorSearchMatch]:
        """Search for the ``top_k`` nearest vectors by cosine similarity."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        if self.size == 0:
            return []

        vec = np.asarray(query_vector, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        elif vec.ndim != 2 or vec.shape[0] != 1:
            raise VectorStoreError(
                f"Expected query_vector shape ({self._dimension},) or (1, {self._dimension}), "
                f"got {vec.shape}."
            )

        if vec.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query vector dimension {vec.shape[1]} does not match index dimension {self._dimension}."
            )

        normalized_query = np.ascontiguousarray(
            l2_normalize_vectors(vec), dtype=np.float32
        )
        k = min(top_k, self.size)
        scores, indices = self._index.search(normalized_query, k)

        matches: list[VectorSearchMatch] = []
        rank_counter = 1
        for raw_score, raw_vid in zip(scores[0], indices[0], strict=True):
            vid = int(raw_vid)
            if vid < 0 or vid >= len(self._doc_ids):
                continue
            matches.append(
                VectorSearchMatch(
                    doc_id=self._doc_ids[vid],
                    category=self._categories[vid],
                    score=float(raw_score),
                    rank=rank_counter,
                    vector_id=vid,
                )
            )
            rank_counter += 1
        return matches

    def get_doc_metadata(self, doc_id: str) -> tuple[int, str | None] | None:
        """Return ``(vector_id, category)`` for ``doc_id`` if present."""
        vid = self._doc_id_to_vid.get(doc_id)
        if vid is None:
            return None
        return vid, self._categories[vid]
