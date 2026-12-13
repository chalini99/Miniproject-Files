"""Hugging Face sentence-transformer embedding wrapper and vector normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384


def l2_normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize 1D or 2D float32 vectors safely without producing NaNs.

    Zero-norm vectors (e.g., from an empty input fallback) remain zero vectors.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D array for normalization, got {arr.ndim}D.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vectors contain NaN or infinite values.")

    if arr.size == 0:
        return arr.copy()

    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr.copy() if norm == 0.0 else (arr / norm).astype(np.float32)

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


@runtime_checkable
class EmbeddingEncoder(Protocol):
    """Protocol for text embedding encoders (real or mock for testing)."""

    @property
    def model_name(self) -> str: ...

    @property
    def model_revision(self) -> str: ...

    @property
    def embedding_dimension(self) -> int: ...

    def encode_documents(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray: ...

    def encode_query(self, query: str) -> np.ndarray: ...


@dataclass(frozen=True)
class EmbeddingModelConfig:
    """Configuration for Hugging Face sentence-transformer embedding inference."""

    model_name: str = DEFAULT_MODEL_NAME
    device: str = "cpu"
    normalize_embeddings: bool = True
    batch_size: int = 32
    max_seq_length: int | None = None

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not self.device.strip():
            raise ValueError("device must be a non-empty string.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if self.max_seq_length is not None and self.max_seq_length < 1:
            raise ValueError("max_seq_length must be at least 1 when specified.")


class HuggingFaceEmbeddingModel:
    """CPU-compatible Hugging Face sentence-transformer wrapper."""

    def __init__(self, config: EmbeddingModelConfig | None = None) -> None:
        self._config = config or EmbeddingModelConfig()
        self._model: Any = None
        self._revision: str = "unknown"
        self._dimension: int | None = None

    @property
    def config(self) -> EmbeddingModelConfig:
        """Return model configuration."""
        return self._config

    @property
    def model_name(self) -> str:
        """Return configured Hugging Face model identifier."""
        return self._config.model_name

    @property
    def model_revision(self) -> str:
        """Return resolved model revision/commit identifier if loaded."""
        return self._revision

    @property
    def embedding_dimension(self) -> int:
        """Return embedding vector dimension (loads model if not yet initialized)."""
        if self._dimension is None:
            self.load()
        assert self._dimension is not None
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        """Return True if the underlying SentenceTransformer is loaded in memory."""
        return self._model is not None

    def load(self) -> None:
        """Load the SentenceTransformer model onto the configured device."""
        if self._model is not None:
            return

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            self._config.model_name,
            device=self._config.device,
        )
        if self._config.max_seq_length is not None:
            model.max_seq_length = self._config.max_seq_length

        if hasattr(model, "get_embedding_dimension"):
            dim = model.get_embedding_dimension()
        else:
            dim = model.get_sentence_embedding_dimension()
        if dim is None or int(dim) < 1:
            raise ValueError(
                f"Invalid embedding dimension returned by {self._config.model_name}: {dim}"
            )

        self._model = model
        self._dimension = int(dim)
        self._revision = self._extract_revision(model)

    @staticmethod
    def _extract_revision(model: Any) -> str:
        """Extract Hugging Face model revision or commit hash from loaded module."""
        first_module = model[0] if hasattr(model, "__len__") and len(model) > 0 else None
        auto_model = getattr(first_module, "auto_model", None)
        cfg = getattr(auto_model, "config", None)
        commit_hash = getattr(cfg, "_commit_hash", None)
        if isinstance(commit_hash, str) and commit_hash.strip():
            return commit_hash.strip()
        return "local_or_default"

    def encode_documents(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Encode a list of documents in batches into a 2D float32 numpy array."""
        if not isinstance(texts, list):
            raise TypeError(f"texts must be a list of str, got {type(texts).__name__}.")

        self.load()
        dim = self.embedding_dimension
        if not texts:
            return np.empty((0, dim), dtype=np.float32)

        effective_batch = batch_size if batch_size is not None else self._config.batch_size
        if effective_batch < 1:
            raise ValueError("batch_size must be at least 1.")

        sanitized = [text if isinstance(text, str) else "" for text in texts]
        encoded = self._model.encode(
            sanitized,
            batch_size=effective_batch,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        arr = np.asarray(encoded, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (len(texts), dim):
            raise ValueError(
                f"Expected embeddings shape ({len(texts)}, {dim}), got {arr.shape}."
            )

        if self._config.normalize_embeddings:
            return l2_normalize_vectors(arr)
        return arr

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 1D float32 numpy array."""
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__}.")
        if not query.strip():
            raise ValueError("query must be a non-empty string.")

        self.load()
        try:
            import torch

            inference_context = torch.inference_mode()
        except (ImportError, AttributeError):
            from contextlib import nullcontext

            inference_context = nullcontext()

        with inference_context:
            encoded = self._model.encode(
                [query],
                batch_size=1,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )

        arr = np.asarray(encoded, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape != (1, self.embedding_dimension):
            raise ValueError(
                f"Expected query embedding shape (1, {self.embedding_dimension}), got {arr.shape}."
            )
        if self._config.normalize_embeddings:
            return l2_normalize_vectors(arr)[0]
        return arr[0]
