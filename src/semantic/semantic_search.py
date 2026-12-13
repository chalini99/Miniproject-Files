"""Independent FAISS + Hugging Face semantic search service for MINISEARCH AI."""

from __future__ import annotations

import time
from pathlib import Path

from src.embeddings import (
    EmbeddingEncoder,
    EmbeddingModelConfig,
    HuggingFaceEmbeddingModel,
    l2_normalize_vectors,
)
from src.semantic.semantic_models import (
    SEMANTIC_RETRIEVAL_METHOD,
    SemanticSearchResponse,
    SemanticSearchResult,
    format_semantic_response,
)
from src.vector_store import FaissVectorIndex, VectorStoreError, load_vector_index


class SemanticSearchService:
    """Independent semantic retrieval service backed by FAISS and SentenceTransformers."""

    def __init__(
        self,
        vector_index: FaissVectorIndex,
        model: EmbeddingEncoder,
        *,
        retrieval_method: str = SEMANTIC_RETRIEVAL_METHOD,
    ) -> None:
        if model.embedding_dimension != vector_index.dimension:
            raise VectorStoreError(
                f"Model embedding dimension ({model.embedding_dimension}) does not match "
                f"FAISS index dimension ({vector_index.dimension})."
            )
        self._vector_index = vector_index
        self._model = model
        self._retrieval_method = retrieval_method
        self._model_initialization_time_ms = 0.0

    @classmethod
    def from_artifacts(
        cls,
        index_path: Path,
        metadata_path: Path,
        *,
        model: EmbeddingEncoder | None = None,
        model_config: EmbeddingModelConfig | None = None,
    ) -> SemanticSearchService:
        """Load persisted FAISS artifacts and bind a compatible embedding model."""
        initialization_start = time.perf_counter()
        # Peek expected model name/dim first if a model was explicitly supplied.
        expected_name = model.model_name if model is not None else None
        expected_dim = model.embedding_dimension if model is not None else None

        vector_index, metadata = load_vector_index(
            index_path,
            metadata_path,
            expected_model_name=expected_name,
            expected_dim=expected_dim,
        )

        resolved_model: EmbeddingEncoder
        if model is not None:
            resolved_model = model
        else:
            cfg = model_config or EmbeddingModelConfig(model_name=str(metadata["model_name"]))
            hf_model = HuggingFaceEmbeddingModel(cfg)
            hf_model.load()
            resolved_model = hf_model

        service = cls(vector_index=vector_index, model=resolved_model)
        service._model_initialization_time_ms = (
            time.perf_counter() - initialization_start
        ) * 1000.0
        return service

    @property
    def vector_index(self) -> FaissVectorIndex:
        """Return the underlying ``FaissVectorIndex``."""
        return self._vector_index

    @property
    def model(self) -> EmbeddingEncoder:
        """Return the active embedding encoder."""
        return self._model

    def search(
        self,
        query: str | None,
        *,
        top_k: int = 5,
    ) -> SemanticSearchResponse:
        """Embed ``query``, normalize consistently, and retrieve top-k FAISS matches."""
        if query is not None and not isinstance(query, str):
            raise TypeError(f"query must be str or None, got {type(query).__name__}.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        original_query = "" if query is None else query
        if not original_query.strip():
            return SemanticSearchResponse(
                original_query=original_query,
                model_name=self._model.model_name,
                retrieval_method=self._retrieval_method,
                total_indexed=self._vector_index.size,
                top_k=top_k,
                results=(),
                query_embedding_time_ms=0.0,
                vector_search_time_ms=0.0,
                execution_time_ms=0.0,
            )

        total_start = time.perf_counter()

        embed_start = time.perf_counter()
        raw_query_vec = self._model.encode_query(original_query)
        embed_ms = (time.perf_counter() - embed_start) * 1000.0

        normalize_start = time.perf_counter()
        normalized_query_vec = l2_normalize_vectors(raw_query_vec)
        normalization_ms = (time.perf_counter() - normalize_start) * 1000.0

        search_start = time.perf_counter()
        matches = self._vector_index.search(normalized_query_vec, top_k=top_k)
        search_ms = (time.perf_counter() - search_start) * 1000.0

        results = tuple(
            SemanticSearchResult(
                doc_id=match.doc_id,
                category=match.category,
                score=match.score,
                rank=match.rank,
                retrieval_method=self._retrieval_method,
                original_query=original_query,
            )
            for match in matches
        )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        return SemanticSearchResponse(
            original_query=original_query,
            model_name=self._model.model_name,
            retrieval_method=self._retrieval_method,
            total_indexed=self._vector_index.size,
            top_k=top_k,
            results=results,
            query_embedding_time_ms=embed_ms,
            vector_search_time_ms=search_ms,
            execution_time_ms=total_ms,
            normalization_time_ms=normalization_ms,
            model_initialization_time_ms=self._model_initialization_time_ms,
        )

    @staticmethod
    def format_response(response: SemanticSearchResponse) -> str:
        """Render a ``SemanticSearchResponse`` as readable text."""
        return format_semantic_response(response)
