"""Unit tests for src.indexing.index_statistics."""

import pytest

from src.indexing.index_statistics import (
    compute_index_statistics,
    format_index_statistics,
)
from src.indexing.inverted_index import InvertedIndex


def test_compute_index_statistics_values() -> None:
    index = InvertedIndex()
    index.add_document("doc_1", ["alpha", "alpha", "beta"])  # len=3, unique=2
    index.add_document("doc_2", ["alpha", "gamma", "gamma", "gamma", "delta"])  # len=5, unique=3
    index.add_document("doc_3", ["beta"])  # len=1, unique=1

    stats = compute_index_statistics(index, top_k=2)

    assert stats.total_documents == 3
    assert stats.total_unique_terms == 4
    assert stats.vocabulary_size == 4
    assert stats.total_term_document_pairs == 6  # (alpha:2, beta:2, gamma:1, delta:1)
    assert stats.total_tokens == 9
    assert stats.avg_unique_terms_per_document == pytest.approx(2.0)
    assert stats.avg_document_length == pytest.approx(3.0)
    assert stats.min_document_length == 1
    assert stats.max_document_length == 5

    # Most frequent by DF: alpha (df=2, tf=3) beats beta (df=2, tf=2)
    assert stats.top_terms_by_df[0].term == "alpha"
    assert stats.top_terms_by_df[0].document_frequency == 2
    assert stats.top_terms_by_df[1].term == "beta"

    # Most frequent by total TF: alpha (tf=3, df=2) vs gamma (tf=3, df=1)
    assert stats.top_terms_by_tf[0].term == "alpha"
    assert stats.top_terms_by_tf[0].total_term_frequency == 3
    assert stats.top_terms_by_tf[1].term == "gamma"

    rendered = format_index_statistics(stats)
    assert "Total documents indexed" in rendered
    assert "Top terms by Document Frequency" in rendered


def test_compute_index_statistics_empty_index() -> None:
    index = InvertedIndex()
    stats = compute_index_statistics(index)

    assert stats.total_documents == 0
    assert stats.total_unique_terms == 0
    assert stats.total_term_document_pairs == 0
    assert stats.avg_document_length == 0.0
    assert stats.min_document_length == 0
    assert stats.max_document_length == 0
    assert stats.top_terms_by_df == ()
    assert stats.top_terms_by_tf == ()
