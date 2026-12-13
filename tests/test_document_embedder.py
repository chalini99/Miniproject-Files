"""Unit tests for src.embeddings.document_embedder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.embeddings.document_embedder import (
    EmbeddingArtifactError,
    generate_document_embeddings,
    load_embeddings,
    save_embeddings,
    validate_existing_embeddings,
)
from src.embeddings.embedding_model import l2_normalize_vectors


class _MockEncoder:
    def __init__(self, dim: int = 4, model_name: str = "mock/model") -> None:
        self._dim = dim
        self._model_name = model_name
        self.batch_calls: list[int] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_revision(self) -> str:
        return "rev-1"

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    def encode_documents(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.batch_calls.append(len(texts))
        rows = []
        for idx, text in enumerate(texts):
            if not text.strip():
                rows.append([0.0] * self._dim)
            else:
                vec = [float(len(text) + idx + 1)] + [1.0] * (self._dim - 1)
                rows.append(vec)
        return l2_normalize_vectors(np.asarray(rows, dtype=np.float32))

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_documents([query])[0]


def _write_sample_jsonl(jsonl_path: Path) -> None:
    rows = [
        {"doc_id": "doc_001", "category": "sci.space", "normalized_text": "orbit shuttle"},
        {"doc_id": "doc_002", "category": "comp.graphics", "normalized_text": "pixel shader"},
        {"doc_id": "doc_003", "category": "misc.empty", "normalized_text": ""},
        {"doc_id": "doc_004", "category": "rec.autos", "normalized_text": "engine car"},
        {"doc_id": "doc_005", "category": "sci.med", "normalized_text": "medical clinic"},
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_batch_embedding_generation_and_empty_document_handling(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "processed.jsonl"
    _write_sample_jsonl(jsonl_path)

    encoder = _MockEncoder(dim=4)
    corpus = generate_document_embeddings(jsonl_path, encoder, batch_size=2)

    assert encoder.batch_calls == [2, 2, 1]
    assert corpus.doc_ids == ("doc_001", "doc_002", "doc_003", "doc_004", "doc_005")
    assert corpus.categories == (
        "sci.space",
        "comp.graphics",
        "misc.empty",
        "rec.autos",
        "sci.med",
    )
    assert corpus.embeddings.shape == (5, 4)
    assert corpus.embeddings.dtype == np.float32
    # Empty document stays zero-safe without NaNs; non-empty docs are unit-norm
    assert np.allclose(corpus.embeddings[2], np.zeros(4, dtype=np.float32))
    assert float(np.linalg.norm(corpus.embeddings[0])) == pytest.approx(1.0)


def test_save_load_and_validate_embeddings_and_overwrite_guard(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "processed.jsonl"
    _write_sample_jsonl(jsonl_path)
    corpus = generate_document_embeddings(jsonl_path, _MockEncoder(dim=4), batch_size=3)

    emb_path = tmp_path / "embeddings.npy"
    meta_path = tmp_path / "embedding_metadata.json"

    emb_bytes, meta_bytes = save_embeddings(corpus, emb_path, meta_path)
    assert emb_bytes > 0 and meta_bytes > 0

    with pytest.raises(FileExistsError):
        save_embeddings(corpus, emb_path, meta_path, force=False)

    reloaded = load_embeddings(emb_path, meta_path, expected_model_name="mock/model")
    assert reloaded.doc_ids == corpus.doc_ids
    assert reloaded.categories == corpus.categories
    assert np.allclose(reloaded.embeddings, corpus.embeddings)

    ok, msg = validate_existing_embeddings(
        emb_path,
        meta_path,
        expected_model_name="mock/model",
        expected_doc_count=5,
    )
    assert ok is True
    assert "Valid embeddings" in msg


def test_load_embeddings_detects_model_mismatch_and_corruption(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "processed.jsonl"
    _write_sample_jsonl(jsonl_path)
    corpus = generate_document_embeddings(jsonl_path, _MockEncoder(dim=4))

    emb_path = tmp_path / "embeddings.npy"
    meta_path = tmp_path / "embedding_metadata.json"
    save_embeddings(corpus, emb_path, meta_path)

    with pytest.raises(EmbeddingArtifactError, match="Model mismatch"):
        load_embeddings(emb_path, meta_path, expected_model_name="other/model")

    meta_path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(EmbeddingArtifactError, match="Failed to parse"):
        load_embeddings(emb_path, meta_path)
