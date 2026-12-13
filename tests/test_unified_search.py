"""Comprehensive unit and integration tests for Phase 6 Unified Search."""

from pathlib import Path

import pytest

from scripts.search_cli import main as search_cli_main
from src.indexing import InvertedIndex, save_index
from src.ranking import RankingEngine
from src.search import (
    KeywordSearchEngine,
    SearchMode,
    SearchRequest,
    UnifiedRankingMethod,
    UnifiedSearchResponse,
    UnifiedSearchService,
)


def _build_test_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document(
        "doc_001",
        ["space", "orbit", "shuttle"],
        category="sci.space",
    )
    index.add_document(
        "doc_002",
        ["space", "space", "orbit", "nasa", "rocket"],
        category="sci.space",
    )
    index.add_document(
        "doc_003",
        ["space", "telescope", "astronomy"],
        category="sci.space",
    )
    index.add_document(
        "doc_004",
        ["computer", "graphics", "shader"],
        category="comp.graphics",
    )
    return index


def test_unified_service_supports_all_ranking_options() -> None:
    index = _build_test_index()
    service = UnifiedSearchService(index)

    none_resp = service.search("space orbit", mode="OR", ranking="none")
    assert isinstance(none_resp, UnifiedSearchResponse)
    assert none_resp.ranking is UnifiedRankingMethod.NONE
    assert none_resp.mode is SearchMode.OR
    assert none_resp.total_matches == 3
    assert all(item.score is None for item in none_resp.results)
    assert none_resp.results[0].explanation.algorithm == "keyword_frequency"
    assert none_resp.results[0].total_term_frequency > 0

    tfidf_resp = service.search(
        SearchRequest(query="space orbit", mode=SearchMode.OR, ranking=UnifiedRankingMethod.TFIDF)
    )
    assert tfidf_resp.ranking is UnifiedRankingMethod.TFIDF
    assert tfidf_resp.total_matches == 3
    assert all(item.score is not None and item.score > 0.0 for item in tfidf_resp.results)
    assert tfidf_resp.results[0].explanation.algorithm == "tfidf"
    assert len(tfidf_resp.results[0].explanation.term_details) >= 1

    bm25_resp = service.search("space orbit", mode="OR", ranking="bm25")
    assert bm25_resp.ranking is UnifiedRankingMethod.BM25
    assert bm25_resp.total_matches == 3
    assert all(item.score is not None and item.score > 0.0 for item in bm25_resp.results)
    assert bm25_resp.results[0].explanation.algorithm == "bm25"
    param_keys = {key for key, _ in bm25_resp.results[0].explanation.parameters}
    assert {"k1", "b", "avgdl", "mode", "total_docs"}.issubset(param_keys)


def test_unified_service_and_and_or_modes() -> None:
    service = UnifiedSearchService(_build_test_index())

    or_resp = service.search("space orbit", mode="OR", ranking="bm25")
    and_resp = service.search("space orbit", mode="AND", ranking="bm25")

    assert or_resp.total_matches == 3
    assert and_resp.total_matches == 2
    assert {item.doc_id for item in and_resp.results} == {"doc_001", "doc_002"}
    assert all(item.matched_terms == ("space", "orbit") for item in and_resp.results)


def test_empty_and_stopword_only_queries() -> None:
    service = UnifiedSearchService(_build_test_index())

    for raw in ("", "   \t\n ", None, "the and of in"):
        for ranking in ("none", "tfidf", "bm25"):
            resp = service.search(raw, ranking=ranking)
            assert resp.total_matches == 0
            assert resp.results == ()
            assert resp.processed_terms == ()


def test_invalid_inputs_raise_clear_errors() -> None:
    service = UnifiedSearchService(_build_test_index())

    with pytest.raises(ValueError, match="Unsupported ranking method"):
        service.search("space", ranking="cosine")

    with pytest.raises(TypeError, match="Ranking method"):
        SearchRequest(query="space", ranking=123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported search mode"):
        service.search("space", mode="XOR")

    with pytest.raises(TypeError, match="Search mode"):
        SearchRequest(query="space", mode=99)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="limit must be at least 1"):
        SearchRequest(query="space", limit=0)

    with pytest.raises(TypeError, match="limit must be an integer"):
        SearchRequest(query="space", limit=True)

    with pytest.raises(TypeError, match="query must be str or None"):
        SearchRequest(query=42)  # type: ignore[arg-type]


def test_result_limits_and_no_matching_documents() -> None:
    service = UnifiedSearchService(_build_test_index())

    limited = service.search("space", mode="OR", ranking="bm25", limit=2)
    assert limited.total_matches == 3
    assert len(limited.results) == 2

    no_hits = service.search("quantum_flux_unknown", mode="OR", ranking="tfidf")
    assert no_hits.total_matches == 0
    assert no_hits.results == ()
    assert no_hits.processed_terms == ("quantum", "flux", "unknown")


def test_response_consistency_with_underlying_engines() -> None:
    index = _build_test_index()
    service = UnifiedSearchService(index)
    keyword_engine = KeywordSearchEngine(index)
    ranking_engine = RankingEngine(index)

    # Keyword none consistency
    unified_kw = service.search("space orbit", mode="OR", ranking="none")
    direct_kw = keyword_engine.search("space orbit", mode="OR")
    assert [item.doc_id for item in unified_kw.results] == [
        r.doc_id for r in direct_kw.results
    ]
    assert [item.total_term_frequency for item in unified_kw.results] == [
        r.total_term_frequency for r in direct_kw.results
    ]

    # TF-IDF and BM25 consistency
    for method in ("tfidf", "bm25"):
        unified_ranked = service.search("space orbit", mode="OR", ranking=method)
        direct_ranked = ranking_engine.search("space orbit", mode="OR", ranking=method)
        assert [
            (item.doc_id, item.score, item.matched_terms)
            for item in unified_ranked.results
        ] == [
            (doc.doc_id, doc.score, doc.matched_terms)
            for doc in direct_ranked.results
        ]


def test_from_index_file_and_cli_backward_compatibility(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_path = tmp_path / "inverted_index.json"
    save_index(_build_test_index(), index_path)

    service = UnifiedSearchService.from_index_file(index_path)
    resp = service.search("space orbit", mode="AND", ranking="bm25")
    assert resp.total_matches == 2
    formatted = service.format_response(resp)
    assert "Ranking: bm25" in formatted
    assert "Score (bm25):" in formatted

    # CLI default (Phase 4 backward compatibility)
    code_none = search_cli_main(
        ["--query", "space orbit", "--mode", "AND", "--index-path", str(index_path)]
    )
    out_none = capsys.readouterr().out
    assert code_none == 0
    assert "Mode: AND" in out_none
    assert "Ranking:" not in out_none
    assert "Total term frequency:" in out_none

    # CLI --ranking none explicit
    code_none_explicit = search_cli_main(
        [
            "--query",
            "space orbit",
            "--ranking",
            "none",
            "--index-path",
            str(index_path),
        ]
    )
    out_none_explicit = capsys.readouterr().out
    assert code_none_explicit == 0
    assert "Results found: 3" in out_none_explicit
    assert "Ranking:" not in out_none_explicit

    # CLI --ranking tfidf and bm25
    for method in ("tfidf", "bm25"):
        code = search_cli_main(
            [
                "--query",
                "space orbit",
                "--ranking",
                method,
                "--limit",
                "2",
                "--index-path",
                str(index_path),
            ]
        )
        out = capsys.readouterr().out
        assert code == 0
        assert f"Ranking: {method}" in out
        assert f"Score ({method}):" in out
        assert "Showing top 2 of 3 matching documents." in out

    # Invalid CLI ranking option
    with pytest.raises(SystemExit) as exc_info:
        search_cli_main(["--query", "space", "--ranking", "invalid"])
    assert exc_info.value.code == 2
