"""Unit tests for src.embeddings.embedding_model using lightweight mocks."""

from __future__ import annotations

import numpy as np
import pytest

from src.embeddings.embedding_model import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_MODEL_NAME,
    EmbeddingModelConfig,
    HuggingFaceEmbeddingModel,
    l2_normalize_vectors,
)


def test_l2_normalize_vectors_1d_and_2d() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float32)
    normed = l2_normalize_vectors(vec)
    assert normed.dtype == np.float32
    assert np.allclose(normed, np.array([0.6, 0.8], dtype=np.float32))
    assert float(np.linalg.norm(normed)) == pytest.approx(1.0)

    mat = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    normed_mat = l2_normalize_vectors(mat)
    assert normed_mat.shape == (3, 2)
    assert float(np.linalg.norm(normed_mat[0])) == pytest.approx(1.0)
    # Zero vector stays zero safely without NaN
    assert np.allclose(normed_mat[1], np.array([0.0, 0.0], dtype=np.float32))
    assert float(np.linalg.norm(normed_mat[2])) == pytest.approx(1.0)


def test_l2_normalize_rejects_non_finite_and_bad_dims() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        l2_normalize_vectors(np.array([1.0, np.nan], dtype=np.float32))
    with pytest.raises(ValueError, match="1D or 2D"):
        l2_normalize_vectors(np.zeros((2, 2, 2), dtype=np.float32))


def test_embedding_model_config_validation() -> None:
    cfg = EmbeddingModelConfig()
    assert cfg.model_name == DEFAULT_MODEL_NAME
    assert cfg.device == "cpu"
    assert cfg.normalize_embeddings is True
    assert DEFAULT_EMBEDDING_DIM == 384

    with pytest.raises(ValueError, match="model_name"):
        EmbeddingModelConfig(model_name="   ")
    with pytest.raises(ValueError, match="batch_size"):
        EmbeddingModelConfig(batch_size=0)


def test_huggingface_model_batch_and_query_encoding_with_mock() -> None:
    class FakeSentenceTransformer:
        max_seq_length = 256

        def get_sentence_embedding_dimension(self) -> int:
            return 4

        def encode(
            self,
            sentences: list[str],
            *,
            batch_size: int,
            convert_to_numpy: bool,
            normalize_embeddings: bool,
            show_progress_bar: bool,
        ) -> np.ndarray:
            assert convert_to_numpy is True
            assert normalize_embeddings is False
            assert show_progress_bar is False
            assert batch_size >= 1
            rows = []
            for text in sentences:
                val = float(max(1, len(text)))
                rows.append([val, 1.0, 0.0, 0.0])
            return np.asarray(rows, dtype=np.float32)

    wrapper = HuggingFaceEmbeddingModel(
        EmbeddingModelConfig(model_name="mock/minilm", device="cpu", batch_size=2)
    )
    wrapper._model = FakeSentenceTransformer()
    wrapper._dimension = 4
    wrapper._revision = "mock-rev"

    docs = wrapper.encode_documents(["alpha", "beta gamma", ""])
    assert docs.shape == (3, 4)
    assert docs.dtype == np.float32
    for row in docs:
        assert float(np.linalg.norm(row)) == pytest.approx(1.0)

    empty = wrapper.encode_documents([])
    assert empty.shape == (0, 4)

    q_vec = wrapper.encode_query("orbital mechanics")
    assert q_vec.shape == (4,)
    assert float(np.linalg.norm(q_vec)) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="non-empty"):
        wrapper.encode_query("   ")
