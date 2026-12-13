"""Unit and corpus integration tests for Phase 7 semantic search."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.semantic_search_cli import main as semantic_cli_main
from src.embeddings import DEFAULT_EMBEDDING_DIM, DEFAULT_MODEL_NAME, load_embeddings
from src.semantic import SEMANTIC_RETRIEVAL_METHOD, SemanticSearchService
from src.vector_store import (
    FaissVectorIndex,
    VectorStoreError,
    load_vector_index,
    save_vector_index,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _TopicMockEncoder:
    """Deterministic 3D topic encoder mapping space/graphics/hockey concepts."""

    @property
    def model_name(self) -> str:
        return "mock/topic-minilm"

    @property
    def model_revision(self) -> str:
        return "mock-rev"

    @property
    def embedding_dimension(self) -> int:
        return 3

    def _embed(self, text: str) -> np.ndarray:
        lowered = text.lower()
        vec = np.array(
            [
                1.0 if any(w in lowered for w in ("space", "orbit", "rocket", "nasa")) else 0.05,
                1.0 if any(w in lowered for w in ("graphics", "shader", "pixel", "render")) else 0.05,
                1.0 if any(w in lowered for w in ("hockey", "goal", "puck", "ice")) else 0.05,
            ],
            dtype=np.float32,
        )
        return (vec / np.linalg.norm(vec)).astype(np.float32)

    def encode_documents(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self._embed(query)


def _build_mock_service() -> SemanticSearchService:
    encoder = _TopicMockEncoder()
    docs = [
        ("doc_space", "sci.space", "orbital rocket propulsion nasa"),
        ("doc_gfx", "comp.graphics", "3d shader pixel render"),
        ("doc_hockey", "rec.sport.hockey", "hockey puck ice goal"),
    ]
    embeddings = encoder.encode_documents([d[2] for d in docs])
    vector_index = FaissVectorIndex(dimension=3)
    vector_index.add_embeddings(
        embeddings,
        doc_ids=[d[0] for d in docs],
        categories=[d[1] for d in docs],
    )
    return SemanticSearchService(vector_index=vector_index, model=encoder)


def test_semantic_search_ordering_and_metadata() -> None:
    service = _build_mock_service()
    response = service.search("spacecraft orbit nasa", top_k=2)

    assert response.original_query == "spacecraft orbit nasa"
    assert response.model_name == "mock/topic-minilm"
    assert response.retrieval_method == SEMANTIC_RETRIEVAL_METHOD
    assert response.total_indexed == 3
    assert response.top_k == 2
    assert len(response.results) == 2

    top = response.results[0]
    assert top.doc_id == "doc_space"
    assert top.category == "sci.space"
    assert top.rank == 1
    assert top.retrieval_method == SEMANTIC_RETRIEVAL_METHOD
    assert top.original_query == "spacecraft orbit nasa"
    assert top.score == pytest.approx(1.0, abs=1e-5)
    assert response.results[0].score >= response.results[1].score


def test_semantic_search_empty_query_and_invalid_inputs() -> None:
    service = _build_mock_service()

    for empty in ("", "   \n\t ", None):
        resp = service.search(empty, top_k=5)
        assert resp.results == ()
        assert resp.execution_time_ms == 0.0

    with pytest.raises(ValueError, match="top_k"):
        service.search("space", top_k=0)

    with pytest.raises(ValueError, match="top_k"):
        service.search("space", top_k=True)

    with pytest.raises(TypeError, match="query must be str or None"):
        service.search(123)  # type: ignore[arg-type]


def test_semantic_service_missing_and_incompatible_index(tmp_path: Path) -> None:
    encoder = _TopicMockEncoder()
    with pytest.raises(FileNotFoundError):
        SemanticSearchService.from_artifacts(
            tmp_path / "missing.faiss",
            tmp_path / "missing.json",
            model=encoder,
        )

    # Dimension mismatch between FaissVectorIndex(dim=4) and 3D encoder
    bad_idx = FaissVectorIndex(dimension=4)
    with pytest.raises(VectorStoreError, match="dimension"):
        SemanticSearchService(vector_index=bad_idx, model=encoder)

    # Incompatible persisted model name
    good_idx = FaissVectorIndex(dimension=3)
    good_idx.add_embeddings(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), ["doc_1"])
    idx_path = tmp_path / "faiss_index.faiss"
    meta_path = tmp_path / "faiss_metadata.json"
    save_vector_index(good_idx, idx_path, meta_path, model_name="other/model")

    with pytest.raises(VectorStoreError, match="Model compatibility mismatch"):
        SemanticSearchService.from_artifacts(idx_path, meta_path, model=encoder)


def test_semantic_cli_missing_index_and_mocked_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Missing FAISS index returns exit code 1 with actionable message
    missing_code = semantic_cli_main(
        [
            "--query",
            "space",
            "--index-path",
            str(tmp_path / "missing.faiss"),
            "--metadata-path",
            str(tmp_path / "missing.json"),
        ]
    )
    missing_err = capsys.readouterr().err
    assert missing_code == 1
    assert "generate_embeddings.py" in missing_err

    # Mocked from_artifacts lets CLI run end-to-end without downloading a model
    mock_service = _build_mock_service()
    monkeypatch.setattr(
        SemanticSearchService,
        "from_artifacts",
        classmethod(lambda cls, *_args, **_kwargs: mock_service),
    )
    code = semantic_cli_main(["--query", "hockey puck", "--top-k", "2"])
    out = capsys.readouterr().out
    assert code == 0
    assert "MINISEARCH AI (Semantic Search)" in out
    assert "1. Document: doc_hockey" in out
    assert "Category: rec.sport.hockey" in out


def test_persisted_1000_doc_semantic_artifacts_integration() -> None:
    """Verify 1,000-doc embedding & FAISS artifacts when built in dataset/processed/."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    emb_path = processed_dir / "embeddings.npy"
    emb_meta_path = processed_dir / "embedding_metadata.json"
    faiss_path = processed_dir / "faiss_index.faiss"
    faiss_meta_path = processed_dir / "faiss_metadata.json"

    if not (
        emb_path.is_file()
        and emb_meta_path.is_file()
        and faiss_path.is_file()
        and faiss_meta_path.is_file()
    ):
        pytest.skip("1,000-document semantic artifacts not yet generated.")

    corpus = load_embeddings(
        emb_path,
        emb_meta_path,
        expected_model_name=DEFAULT_MODEL_NAME,
    )
    vector_index, faiss_meta = load_vector_index(
        faiss_path,
        faiss_meta_path,
        expected_model_name=DEFAULT_MODEL_NAME,
        expected_dim=DEFAULT_EMBEDDING_DIM,
    )

    assert len(corpus.doc_ids) == 1000
    assert corpus.embeddings.shape == (1000, DEFAULT_EMBEDDING_DIM)
    assert vector_index.size == 1000
    assert vector_index.dimension == DEFAULT_EMBEDDING_DIM
    assert vector_index.doc_ids == corpus.doc_ids
    assert faiss_meta["index_type"] == "IndexFlatIP"
