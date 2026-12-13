"""Unit tests for src.search.result_formatter and scripts.search_cli."""

from pathlib import Path

from scripts.search_cli import main as search_cli_main
from src.indexing import InvertedIndex, save_index
from src.search.keyword_search import (
    KeywordSearchEngine,
    SearchMode,
    SearchResponse,
    SearchResult,
)
from src.search.result_formatter import format_search_response


def test_format_search_response_with_results() -> None:
    response = SearchResponse(
        original_query="python machine",
        normalized_query="python machine",
        query_terms=("python", "machine"),
        mode=SearchMode.AND,
        total_results=2,
        results=(
            SearchResult(
                doc_id="doc_001",
                category="comp.lang.python",
                matched_terms=("python", "machine"),
                total_term_frequency=2,
                original_query="python machine",
            ),
            SearchResult(
                doc_id="doc_004",
                category="comp.ai",
                matched_terms=("python", "machine"),
                total_term_frequency=2,
                original_query="python machine",
            ),
        ),
    )

    output = format_search_response(response)
    assert "MINISEARCH AI" in output
    assert "Query: python machine" in output
    assert "Mode: AND" in output
    assert "Results found: 2" in output
    assert "1. Document: doc_001" in output
    assert "Category: comp.lang.python" in output
    assert "Matched terms: python, machine" in output
    assert "Total term frequency: 2" in output
    assert "2. Document: doc_004" in output


def test_format_empty_results_and_or_mode() -> None:
    empty_terms_resp = SearchResponse(
        original_query="the and",
        normalized_query="the and",
        query_terms=(),
        mode=SearchMode.OR,
        total_results=0,
        results=(),
    )
    empty_output = format_search_response(empty_terms_resp)
    assert "Query: the and" in empty_output
    assert "Mode: OR" in empty_output
    assert "Results found: 0" in empty_output
    assert "No matching documents found" in empty_output

    no_hits_resp = SearchResponse(
        original_query="quantum",
        normalized_query="quantum",
        query_terms=("quantum",),
        mode=SearchMode.OR,
        total_results=0,
        results=(),
    )
    no_hits_output = format_search_response(no_hits_resp)
    assert "Mode: OR" in no_hits_output
    assert "Results found: 0" in no_hits_output
    assert "No matching documents found." in no_hits_output


def test_search_cli_with_temp_index(tmp_path: Path, capsys) -> None:
    index = InvertedIndex()
    index.add_document("doc_001", ["python", "machine"], category="comp.ai")
    index.add_document("doc_002", ["python", "web"], category="comp.web")

    index_path = tmp_path / "inverted_index.json"
    save_index(index, index_path)

    exit_code = search_cli_main(
        ["--query", "python machine", "--mode", "AND", "--index-path", str(index_path)]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Query: python machine" in captured.out
    assert "Mode: AND" in captured.out
    assert "Results found: 1" in captured.out
    assert "Document: doc_001" in captured.out


def test_search_cli_missing_and_corrupt_index(tmp_path: Path, capsys) -> None:
    missing_code = search_cli_main(
        ["--query", "python", "--index-path", str(tmp_path / "missing.json")]
    )
    missing_err = capsys.readouterr().err
    assert missing_code == 1
    assert "not found" in missing_err

    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{bad json", encoding="utf-8")
    corrupt_code = search_cli_main(
        ["--query", "python", "--index-path", str(corrupt_path)]
    )
    corrupt_err = capsys.readouterr().err
    assert corrupt_code == 1
    assert "Failed to load inverted index" in corrupt_err


def test_formatter_truncation_notice_with_limit() -> None:
    index = InvertedIndex()
    index.add_document("doc_1", ["python"])
    index.add_document("doc_2", ["python"])
    engine = KeywordSearchEngine(index)
    response = engine.search("python", limit=1)

    output = format_search_response(response)
    assert "Results found: 2" in output
    assert "Showing top 1 of 2 matching documents." in output
