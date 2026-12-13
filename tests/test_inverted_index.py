"""Unit tests for src.indexing.inverted_index."""

import pytest

from src.indexing.inverted_index import InvertedIndex, Posting


def test_add_documents_and_term_frequencies() -> None:
    index = InvertedIndex()
    index.add_document("doc_1", ["python", "search", "python", "index"], category="tech")
    index.add_document("doc_2", ["python", "ranking", "bm25"], category="tech")

    assert index.get_document_count() == 2
    assert index.get_term_count() == 5
    assert index.contains_term("python") is True
    assert index.contains_term("missing") is False

    assert index.get_document_frequency("python") == 2
    assert index.get_document_frequency("search") == 1
    assert index.get_document_frequency("missing") == 0

    assert index.get_term_frequency("python", "doc_1") == 2
    assert index.get_term_frequency("python", "doc_2") == 1
    assert index.get_term_frequency("search", "doc_2") == 0

    assert index.get_postings("python") == [
        Posting(doc_id="doc_1", term_frequency=2),
        Posting(doc_id="doc_2", term_frequency=1),
    ]
    assert index.search_exact("python") == [
        Posting(doc_id="doc_1", term_frequency=2),
        Posting(doc_id="doc_2", term_frequency=1),
    ]
    assert index.get_postings("missing") == []
    assert index.get_vocabulary() == ["bm25", "index", "python", "ranking", "search"]


def test_get_vocabulary_sorted_and_count() -> None:
    index = InvertedIndex()
    index.add_document("doc_1", ["python", "search", "python", "index"])
    index.add_document("doc_2", ["python", "ranking", "bm25"])

    assert index.get_term_count() == 5
    assert index.get_vocabulary() == ["bm25", "index", "python", "ranking", "search"]


def test_empty_document_handling() -> None:
    index = InvertedIndex()
    index.add_document("doc_empty", [], category="misc")

    assert index.get_document_count() == 1
    assert index.get_term_count() == 0
    assert index.contains_document("doc_empty") is True
    record = index.get_document_record("doc_empty")
    assert record is not None
    assert record.length == 0
    assert record.unique_terms == ()


def test_readding_document_does_not_duplicate_postings() -> None:
    index = InvertedIndex()
    index.add_document("doc_1", ["alpha", "beta", "alpha"])
    index.add_document("doc_1", ["alpha", "gamma"])

    assert index.get_document_count() == 1
    assert index.get_term_frequency("alpha", "doc_1") == 1
    assert index.get_document_frequency("beta") == 0
    assert index.contains_term("beta") is False
    assert index.get_postings("alpha") == [Posting(doc_id="doc_1", term_frequency=1)]


def test_remove_document_and_orphan_term_cleanup() -> None:
    index = InvertedIndex()
    index.add_document("doc_1", ["shared", "unique1"])
    index.add_document("doc_2", ["shared", "unique2"])

    index.remove_document("doc_1")

    assert index.get_document_count() == 1
    assert index.contains_document("doc_1") is False
    assert index.contains_term("unique1") is False
    assert index.get_document_frequency("unique1") == 0
    assert index.get_postings("unique1") == []

    assert index.contains_term("shared") is True
    assert index.get_document_frequency("shared") == 1
    assert index.get_postings("shared") == [Posting(doc_id="doc_2", term_frequency=1)]

    # Removing last document clears remaining terms cleanly.
    index.remove_document("doc_2")
    assert index.get_document_count() == 0
    assert index.get_term_count() == 0
    assert index.get_vocabulary() == []

    with pytest.raises(KeyError):
        index.remove_document("doc_2")


def test_rejects_string_passed_as_tokens() -> None:
    index = InvertedIndex()
    with pytest.raises(TypeError):
        index.add_document("doc_1", "not_a_list")
