"""Unit tests for src.ranking.ranking_engine and CLI --ranking integration."""

from pathlib import Path

import pytest

from scripts.search_cli import main as search_cli_main
from src.indexing import InvertedIndex, save_index
from src.ranking import RankingEngine, RankingMethod
from src.search import SearchMode


def _build_test_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document(
        "doc_b",
        ["space", "orbit"],
        category="sci.space",
    )
    index.add_document(
        "doc_a",
        ["space", "orbit"],
        category="sci.space",
    )
    index.add_document(
        "doc_c",
        ["space", "space", "orbit", "shuttle", "nasa"],
        category="sci.space",
    )
    index.add_document(
        "doc_d",
        ["space", "computer", "graphics"],
        category="comp.graphics",
    )
    return index


def test_ranking_engine_tfidf_and_bm25_ordering_and_tie_breaking() -> None:
    engine = RankingEngine(_build_test_index())

    tfidf_res = engine.search("space orbit", ranking="tfidf")
    assert tfidf_res.method is RankingMethod.TFIDF
    assert tfidf_res.mode is SearchMode.OR
    assert tfidf_res.original_query == "space orbit"
    assert tfidf_res.query_terms == ("space", "orbit")
    assert tfidf_res.total_results == 4
    # doc_a and doc_b tie on exact same length & terms -> deterministic doc_id tie-break
    doc_ids_tfidf = [item.doc_id for item in tfidf_res.results]
    assert doc_ids_tfidf.index("doc_a") < doc_ids_tfidf.index("doc_b")
    assert tfidf_res.results[0].score >= tfidf_res.results[1].score >= tfidf_res.results[2].score

    bm25_res = engine.search("space orbit", ranking=RankingMethod.BM25)
    assert bm25_res.method is RankingMethod.BM25
    assert bm25_res.total_results == 4
    doc_ids_bm25 = [item.doc_id for item in bm25_res.results]
    assert doc_ids_bm25.index("doc_a") < doc_ids_bm25.index("doc_b")
    assert bm25_res.results[0].score >= bm25_res.results[1].score


def test_ranking_engine_preserves_metadata_and_supports_and_mode() -> None:
    engine = RankingEngine(_build_test_index())

    and_res = engine.search("space orbit", ranking="bm25", mode="AND", limit=2)
    assert and_res.mode is SearchMode.AND
    assert and_res.total_results == 3  # doc_d does not contain "orbit"
    assert len(and_res.results) == 2
    for doc in and_res.results:
        assert doc.category == "sci.space"
        assert set(doc.matched_terms) == {"space", "orbit"}
        assert len(doc.term_contributions) == 2


def test_ranking_engine_invalid_method_empty_and_unknown_queries() -> None:
    engine = RankingEngine(_build_test_index())

    with pytest.raises(ValueError, match="Unsupported ranking method"):
        engine.search("space", ranking="cosine")

    with pytest.raises(ValueError, match="limit must be at least 1"):
        engine.search("space", ranking="tfidf", limit=0)

    empty_res = engine.search("the and of", ranking="bm25")
    assert empty_res.total_results == 0
    assert empty_res.results == ()

    unknown_res = engine.search("quantum_flux_xyz", ranking="tfidf")
    assert unknown_res.total_results == 0
    assert unknown_res.results == ()


def test_search_cli_ranking_options_and_backward_compat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index_path = tmp_path / "inverted_index.json"
    save_index(_build_test_index(), index_path)

    # Default behavior (no --ranking) matches Phase 4 unranked output
    code_default = search_cli_main(
        ["--query", "space orbit", "--mode", "AND", "--index-path", str(index_path)]
    )
    out_default = capsys.readouterr().out
    assert code_default == 0
    assert "Mode: AND" in out_default
    assert "Total term frequency:" in out_default
    assert "Ranking:" not in out_default

    # --ranking tfidf
    code_tfidf = search_cli_main(
        [
            "--query",
            "space orbit",
            "--ranking",
            "tfidf",
            "--limit",
            "2",
            "--index-path",
            str(index_path),
        ]
    )
    out_tfidf = capsys.readouterr().out
    assert code_tfidf == 0
    assert "Ranking: tfidf" in out_tfidf
    assert "Score (tfidf):" in out_tfidf
    assert "Showing top 2 of 4 matching documents." in out_tfidf

    # --ranking bm25
    code_bm25 = search_cli_main(
        [
            "--query",
            "space orbit",
            "--ranking",
            "bm25",
            "--index-path",
            str(index_path),
        ]
    )
    out_bm25 = capsys.readouterr().out
    assert code_bm25 == 0
    assert "Ranking: bm25" in out_bm25
    assert "Score (bm25):" in out_bm25
