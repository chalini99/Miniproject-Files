"""Integration tests for HybridSearchService, CLI, and IR evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.hybrid_search_cli import main as hybrid_cli_main
from src.hybrid import (
    HybridMode,
    HybridSearchRequest,
    HybridSearchService,
    RelevanceJudgment,
    evaluate_retrieval,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.ranking import RankedDocument, RankingMethod, RankingResult, TermContribution
from src.search import SearchMode
from src.semantic import (
    SEMANTIC_RETRIEVAL_METHOD,
    SemanticSearchResponse,
    SemanticSearchResult,
)


class _MockLexicalEngine:
    def __init__(self, docs: list[RankedDocument]) -> None:
        self._docs = docs

    def search(
        self,
        query: str | None,
        *,
        ranking: str | RankingMethod = RankingMethod.BM25,
        mode: str | SearchMode = SearchMode.OR,
        limit: int | None = None,
    ) -> RankingResult:
        sliced = self._docs if limit is None else self._docs[:limit]
        return RankingResult(
            original_query="" if query is None else query,
            normalized_query="" if query is None else query.lower(),
            query_terms=("space", "orbit"),
            method=RankingMethod.BM25,
            mode=SearchMode.OR,
            total_results=len(self._docs),
            results=tuple(sliced),
        )


class _MockSemanticService:
    def __init__(self, hits: list[SemanticSearchResult]) -> None:
        self._hits = hits

    def search(
        self,
        query: str | None,
        *,
        top_k: int = 5,
    ) -> SemanticSearchResponse:
        sliced = self._hits[:top_k]
        return SemanticSearchResponse(
            original_query="" if query is None else query,
            model_name="mock/all-MiniLM-L6-v2",
            retrieval_method=SEMANTIC_RETRIEVAL_METHOD,
            total_indexed=100,
            top_k=top_k,
            results=tuple(sliced),
            query_embedding_time_ms=1.0,
            vector_search_time_ms=0.2,
            execution_time_ms=1.2,
        )


def _build_mock_hybrid_service() -> HybridSearchService:
    bm25_docs = [
        RankedDocument(
            doc_id="doc_both",
            category="sci.space",
            score=10.5,
            matched_terms=("space", "orbit"),
            term_contributions=(
                TermContribution("space", 2, 2.0, 4.0),
                TermContribution("orbit", 2, 3.25, 6.5),
            ),
            original_query="space orbit",
        ),
        RankedDocument(
            doc_id="doc_lex_only",
            category="sci.space",
            score=7.0,
            matched_terms=("orbit",),
            term_contributions=(TermContribution("orbit", 2, 3.5, 7.0),),
            original_query="space orbit",
        ),
    ]
    semantic_hits = [
        SemanticSearchResult(
            doc_id="doc_sem_only",
            category="sci.space",
            score=0.91,
            rank=1,
            retrieval_method=SEMANTIC_RETRIEVAL_METHOD,
            original_query="space orbit",
        ),
        SemanticSearchResult(
            doc_id="doc_both",
            category="sci.space",
            score=0.84,
            rank=2,
            retrieval_method=SEMANTIC_RETRIEVAL_METHOD,
            original_query="space orbit",
        ),
    ]
    return HybridSearchService(
        lexical_engine=_MockLexicalEngine(bm25_docs),
        semantic_service=_MockSemanticService(semantic_hits),
    )


def test_hybrid_merges_deduplicates_and_explains_contributions() -> None:
    service = _build_mock_hybrid_service()
    response = service.search("space orbit", mode=HybridMode.HYBRID, top_k=5, rrf_k=60)

    assert response.mode is HybridMode.HYBRID
    assert response.total_candidates == 3
    assert [item.doc_id for item in response.results] == [
        "doc_both",
        "doc_sem_only",
        "doc_lex_only",
    ]

    top = response.results[0]
    assert top.doc_id == "doc_both"
    assert top.category == "sci.space"
    assert top.bm25_rank == 1
    assert top.bm25_score == pytest.approx(10.5)
    assert top.semantic_rank == 2
    assert top.semantic_similarity == pytest.approx(0.84)
    assert top.retrieved_by == ("bm25", "semantic")
    assert top.final_score == pytest.approx((1.0 / 61.0) + (1.0 / 62.0))

    # Contributions must sum exactly to final_score
    for item in response.results:
        contrib_sum = sum(c.weighted_contribution for c in item.contributions)
        assert contrib_sum == pytest.approx(item.final_score)


def test_artifact_factory_defers_semantic_service_until_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.hybrid import hybrid_search
    from src.indexing import InvertedIndex
    from src.semantic import SemanticSearchService

    semantic_loads = 0

    def build_semantic_service(cls, index_path, metadata_path):
        nonlocal semantic_loads
        semantic_loads += 1
        return _MockSemanticService([])

    monkeypatch.setattr(hybrid_search, "load_index", lambda _path: InvertedIndex())
    monkeypatch.setattr(SemanticSearchService, "from_artifacts", classmethod(build_semantic_service))

    service = HybridSearchService.from_artifacts(
        inverted_index_path=Path("index.json"),
        faiss_index_path=Path("faiss.index"),
        faiss_metadata_path=Path("faiss.json"),
        lazy_semantic=True,
    )
    assert semantic_loads == 0

    service.search("space", mode=HybridMode.BM25)
    assert semantic_loads == 0

    service.search("space", mode=HybridMode.SEMANTIC)
    assert semantic_loads == 1


def test_weighted_hybrid_and_individual_baselines() -> None:
    service = _build_mock_hybrid_service()

    # Heavy semantic weight promotes semantic rank-1 doc_sem_only above doc_lex_only
    weighted = service.search(
        HybridSearchRequest(
            query="space orbit",
            mode=HybridMode.WEIGHTED_HYBRID,
            top_k=3,
            rrf_k=60,
            lexical_weight=0.2,
            semantic_weight=0.8,
        )
    )
    assert [item.doc_id for item in weighted.results] == [
        "doc_both",
        "doc_sem_only",
        "doc_lex_only",
    ]
    for item in weighted.results:
        assert sum(c.weighted_contribution for c in item.contributions) == pytest.approx(
            item.final_score
        )

    # BM25 baseline
    bm25_resp = service.search("space orbit", mode=HybridMode.BM25, top_k=1)
    assert len(bm25_resp.results) == 1
    assert bm25_resp.results[0].doc_id == "doc_both"
    assert bm25_resp.results[0].semantic_rank is None
    assert bm25_resp.results[0].final_score == pytest.approx(10.5)

    # Semantic baseline
    sem_resp = service.search("space orbit", mode=HybridMode.SEMANTIC, top_k=1)
    assert len(sem_resp.results) == 1
    assert sem_resp.results[0].doc_id == "doc_sem_only"
    assert sem_resp.results[0].bm25_rank is None
    assert sem_resp.results[0].final_score == pytest.approx(0.91)


def test_empty_queries_missing_results_and_validation_errors() -> None:
    service = _build_mock_hybrid_service()

    for empty in ("", "   \n ", None):
        resp = service.search(empty, mode="hybrid")
        assert resp.total_candidates == 0
        assert resp.results == ()

    empty_service = HybridSearchService(
        lexical_engine=_MockLexicalEngine([]),
        semantic_service=_MockSemanticService([]),
    )
    no_hits = empty_service.search("missing terms", mode="hybrid")
    assert no_hits.total_candidates == 0
    assert no_hits.results == ()

    with pytest.raises(ValueError, match="Unsupported hybrid mode"):
        HybridSearchRequest(query="x", mode="invalid_mode")

    with pytest.raises(ValueError, match="positive"):
        HybridSearchRequest(
            query="x",
            mode="weighted_hybrid",
            lexical_weight=0.0,
            semantic_weight=0.0,
        )

    with pytest.raises(ValueError, match="rrf_k"):
        HybridSearchRequest(query="x", rrf_k=0)

    with pytest.raises(ValueError, match="top_k"):
        HybridSearchRequest(query="x", top_k=0)


def test_hybrid_cli_with_mocked_service(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mock_service = _build_mock_hybrid_service()
    monkeypatch.setattr(
        HybridSearchService,
        "from_artifacts",
        classmethod(lambda cls, **_kwargs: mock_service),
    )

    code = hybrid_cli_main(
        [
            "--query",
            "space orbit",
            "--mode",
            "weighted_hybrid",
            "--lexical-weight",
            "0.4",
            "--semantic-weight",
            "0.6",
            "--top-k",
            "2",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "MINISEARCH AI (Hybrid Search)" in out
    assert "Mode: weighted_hybrid" in out
    assert "1. Document: doc_both" in out
    assert "Contributions:" in out

    # Invalid zero-weights rejected at CLI
    bad_code = hybrid_cli_main(
        [
            "--query",
            "space",
            "--mode",
            "weighted_hybrid",
            "--lexical-weight",
            "0.0",
            "--semantic-weight",
            "0.0",
        ]
    )
    assert bad_code == 2


def test_retrieval_evaluation_metrics() -> None:
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = {"d2": 2.0, "d4": 1.0}

    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, k=4) == pytest.approx(1.0)
    assert mean_reciprocal_rank([(retrieved, relevant)]) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=4) < 1.0

    summary = evaluate_retrieval(
        [(RelevanceJudgment(query="q1", relevant_docs=relevant), retrieved)],
        k=4,
    )
    assert summary.num_queries == 1
    assert summary.mrr == pytest.approx(0.5)
    assert summary.mean_recall_at_k == pytest.approx(1.0)
