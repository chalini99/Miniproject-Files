"""FAISS vector store package for MINISEARCH AI."""

from src.vector_store.faiss_index import (
    FaissVectorIndex,
    VectorSearchMatch,
    VectorStoreError,
)
from src.vector_store.vector_storage import (
    EXPECTED_INDEX_TYPE,
    EXPECTED_METRIC,
    VECTOR_INDEX_FORMAT_VERSION,
    load_vector_index,
    save_vector_index,
)

__all__ = [
    "EXPECTED_INDEX_TYPE",
    "EXPECTED_METRIC",
    "VECTOR_INDEX_FORMAT_VERSION",
    "FaissVectorIndex",
    "VectorSearchMatch",
    "VectorStoreError",
    "load_vector_index",
    "save_vector_index",
]
