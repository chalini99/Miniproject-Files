"""Unit tests for src.vector_store.faiss_index and vector_storage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.vector_store import (
    FaissVectorIndex,
    VectorStoreError,
    load_vector_index,
    save_vector_index,
)


def test_faiss_index_creation_and_cosine_similarity() -> None:
    index = FaissVectorIndex(dimension=3)
    # Orthogonal and angled vectors (unnormalized inputs get normalized consistently)
    vectors = np.array(
        [
            [2.0, 0.0, 0.0],  # doc_x: cosine with [1,0,0] == 1.0
            [1.0, 1.0, 0.0],  # doc_y: cosine with [1,0,0] == ~0.7071
            [0.0, 0.0, 5.0],  # doc_z: cosine with [1,0,0] == 0.0
        ],
        dtype=np.float32,
    )
    index.add_embeddings(
        vectors,
        doc_ids=["doc_x", "doc_y", "doc_z"],
        categories=["cat_a", "cat_b", "cat_c"],
    )

    assert index.size == 3
    assert index.dimension == 3
    assert index.doc_ids == ("doc_x", "doc_y", "doc_z")

    matches = index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=3)
    assert [m.doc_id for m in matches] == ["doc_x", "doc_y", "doc_z"]
    assert [m.rank for m in matches] == [1, 2, 3]
    assert matches[0].score == pytest.approx(1.0, abs=1e-5)
    assert matches[1].score == pytest.approx(1.0 / np.sqrt(2.0), abs=1e-5)
    assert matches[2].score == pytest.approx(0.0, abs=1e-5)
    assert matches[0].category == "cat_a"


def test_faiss_rejects_duplicate_ids_and_bad_dimensions() -> None:
    index = FaissVectorIndex(dimension=3)
    index.add_embeddings(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), ["doc_1"])

    with pytest.raises(VectorStoreError, match="Duplicate doc_id"):
        index.add_embeddings(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), ["doc_1"])

    with pytest.raises(VectorStoreError, match="dimension"):
        index.add_embeddings(np.array([[1.0, 0.0]], dtype=np.float32), ["doc_2"])

    with pytest.raises(VectorStoreError, match="dimension"):
        index.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)


def test_save_load_overwrite_and_compatibility_validation(tmp_path: Path) -> None:
    index = FaissVectorIndex(dimension=3)
    index.add_embeddings(
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
        doc_ids=["doc_1", "doc_2"],
        categories=["sci.space", "comp.graphics"],
    )

    idx_path = tmp_path / "faiss_index.faiss"
    meta_path = tmp_path / "faiss_metadata.json"

    idx_bytes, meta_bytes = save_vector_index(
        index,
        idx_path,
        meta_path,
        model_name="mock/minilm",
        model_revision="rev-42",
    )
    assert idx_bytes > 0 and meta_bytes > 0

    with pytest.raises(FileExistsError):
        save_vector_index(
            index,
            idx_path,
            meta_path,
            model_name="mock/minilm",
            force=False,
        )

    reloaded, meta = load_vector_index(
        idx_path,
        meta_path,
        expected_model_name="mock/minilm",
        expected_dim=3,
    )
    assert reloaded.size == 2
    assert reloaded.doc_ids == ("doc_1", "doc_2")
    assert meta["model_revision"] == "rev-42"

    matches = reloaded.search(np.array([0.0, 1.0, 0.0], dtype=np.float32), top_k=1)
    assert len(matches) == 1
    assert matches[0].doc_id == "doc_2"

    # Compatibility mismatches raise VectorStoreError
    with pytest.raises(VectorStoreError, match="Model compatibility mismatch"):
        load_vector_index(idx_path, meta_path, expected_model_name="wrong/model")

    with pytest.raises(VectorStoreError, match="Dimension compatibility mismatch"):
        load_vector_index(idx_path, meta_path, expected_dim=384)

    with pytest.raises(FileNotFoundError):
        load_vector_index(tmp_path / "missing.faiss", meta_path)
