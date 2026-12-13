"""Hugging Face sentence-transformer embeddings package for MINISEARCH AI."""

from src.embeddings.document_embedder import (
    EMBEDDING_FORMAT_VERSION,
    DocumentTextItem,
    EmbeddedCorpus,
    EmbeddingArtifactError,
    generate_document_embeddings,
    load_embeddings,
    load_processed_documents,
    save_embeddings,
    validate_existing_embeddings,
)
from src.embeddings.embedding_model import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_NAME,
    EmbeddingEncoder,
    EmbeddingModelConfig,
    HuggingFaceEmbeddingModel,
    l2_normalize_vectors,
)

__all__ = [
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_MODEL_NAME",
    "EMBEDDING_FORMAT_VERSION",
    "DocumentTextItem",
    "EmbeddedCorpus",
    "EmbeddingArtifactError",
    "EmbeddingEncoder",
    "EmbeddingModelConfig",
    "HuggingFaceEmbeddingModel",
    "generate_document_embeddings",
    "l2_normalize_vectors",
    "load_embeddings",
    "load_processed_documents",
    "save_embeddings",
    "validate_existing_embeddings",
]
