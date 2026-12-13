"""Unit tests for src.search.keyword_search."""

import pytest

from src.indexing import InvertedIndex
from src.search.keyword_search import KeywordSearchEngine, SearchMode


def _build_sample_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document(
        "doc_001",
        ["python", "machine", "learning"],
        category="comp.ai",
    )
    index.add_document(
        "doc_002",
        ["python", "programming", "python"],
        category="comp.lang.python",
    )
    index.add_document(
        "doc_003",
        ["machine", "learning", "algorithms"],
        category="comp.ai",
    )
    index.add_document(
        "doc_004",
        ["python", "machine", "learning", "programming"],
        category="comp.ai",
    )
    return index


def test_exact_single_term_search() -> None:
    engine = KeywordSearchEngine(_build_sample_index())
    response = engine.search_exact("python")

    assert response.original_query == "python"
    assert response.query_terms == ("python",)
    assert response.total_results == 3
    # doc_002 has tf=2 for "python", then doc_001 (tf=1) and doc_004 (tf=1) by doc_id
    assert [r.doc_id for r in response.results] == ["doc_002", "doc_001", "doc_004"]
    assert response.results[0].category == "comp.lang.python"
    assert response.results[0].matched_terms == ("python",)
    assert response.results[0].total_term_frequency == 2


def test_multi_term_or_search() -> None:
    engine = KeywordSearchEngine(_build_sample_index())
    response = engine.search("python machine", mode=SearchMode.OR)

    assert response.mode is SearchMode.OR
    assert response.total_results == 4
    # 2-term matches (doc_001, doc_004) appear before 1-term matches (doc_002, doc_003)
    assert [r.doc_id for r in response.results] == [
        "doc_001",
        "doc_004",
        "doc_002",
        "doc_003",
    ]
    assert response.results[0].matched_terms == ("python", "machine")
    assert response.results[0].total_term_frequency == 2
    assert response.results[2].matched_terms == ("python",)
    assert response.results[2].total_term_frequency == 2


def test_multi_term_and_search() -> None:
    engine = KeywordSearchEngine(_build_sample_index())
    response = engine.search("python machine", mode="AND")

    assert response.mode is SearchMode.AND
    assert response.total_results == 2
    assert [r.doc_id for r in response.results] == ["doc_001", "doc_004"]
    for item in response.results:
        assert item.category == "comp.ai"
        assert item.matched_terms == ("python", "machine")
        assert item.total_term_frequency == 2


def test_missing_terms_in_and_and_or_modes() -> None:
    engine = KeywordSearchEngine(_build_sample_index())

    and_resp = engine.search("python unknownterm", mode=SearchMode.AND)
    assert and_resp.total_results == 0
    assert and_resp.results == ()

    or_resp = engine.search("python unknownterm", mode=SearchMode.OR)
    assert or_resp.total_results == 3
    assert [r.doc_id for r in or_resp.results] == ["doc_002", "doc_001", "doc_004"]

    none_resp = engine.search("nonexistent_term_xyz", mode=SearchMode.OR)
    assert none_resp.total_results == 0
    assert none_resp.results == ()


def test_empty_query_handling() -> None:
    engine = KeywordSearchEngine(_build_sample_index())
    for raw_query in ("", "   ", "the and of", None):
        response = engine.search(raw_query, mode=SearchMode.AND)
        assert response.total_results == 0
        assert response.results == ()
        assert response.query_terms == ()


def test_repeated_query_terms_do_not_double_count_tf() -> None:
    engine = KeywordSearchEngine(_build_sample_index())
    single = engine.search("python", mode=SearchMode.AND)
    repeated = engine.search("python PYTHON python!", mode=SearchMode.AND)

    assert repeated.query_terms == ("python",)
    assert repeated.total_results == single.total_results
    assert [
        (r.doc_id, r.matched_terms, r.total_term_frequency) for r in repeated.results
    ] == [
        (r.doc_id, r.matched_terms, r.total_term_frequency) for r in single.results
    ]


def test_deterministic_ordering_and_limit() -> None:
    engine = KeywordSearchEngine(_build_sample_index())
    first = engine.search("python machine", mode=SearchMode.OR)
    second = engine.search("python machine", mode=SearchMode.OR)
    assert first.results == second.results

    limited = engine.search("python machine", mode=SearchMode.OR, limit=2)
    assert limited.total_results == 4
    assert len(limited.results) == 2
    assert [r.doc_id for r in limited.results] == ["doc_001", "doc_004"]


def test_invalid_mode_or_limit_raises_value_error() -> None:
    engine = KeywordSearchEngine(_build_sample_index())
    with pytest.raises(ValueError, match="Unsupported search mode"):
        engine.search("python", mode="XOR")
    with pytest.raises(ValueError, match="limit must be at least 1"):
        engine.search("python", limit=0)
