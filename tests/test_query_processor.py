"""Unit tests for src.search.query_processor."""

import pytest

from src.search.query_processor import QueryProcessor


def test_basic_query_normalization_and_tokenization() -> None:
    processor = QueryProcessor()
    processed = processor.process("  Python 3.11   SEARCH Engine!  ")

    assert processed.original_query == "  Python 3.11   SEARCH Engine!  "
    assert processed.normalized_query == "python 3.11 search engine"
    assert processed.tokens == ("python", "3.11", "search", "engine")
    assert processed.unique_terms == ("python", "3.11", "search", "engine")
    assert processed.is_empty is False


def test_stopword_removal_matches_indexing_policy() -> None:
    processor = QueryProcessor()
    processed = processor.process("The Python in the Windows System")

    # Grammatical stopwords ("the", "in") are removed while technical terms stay.
    assert processed.tokens == ("python", "windows", "system")
    assert processed.unique_terms == ("python", "windows", "system")


def test_empty_and_punctuation_only_queries() -> None:
    processor = QueryProcessor()

    for raw in ("", "   \t\n ", "!!!---???", "the and of", None):
        processed = processor.process(raw)
        assert processed.unique_terms == ()
        assert processed.is_empty is True


def test_repeated_terms_and_punctuation() -> None:
    processor = QueryProcessor()
    processed = processor.process("Python, python! Machine... PYTHON?")

    assert processed.tokens == ("python", "python", "machine", "python")
    assert processed.unique_terms == ("python", "machine")
    assert processed.is_empty is False


def test_invalid_query_type_raises_type_error() -> None:
    processor = QueryProcessor()
    with pytest.raises(TypeError):
        processor.process(12345)  # type: ignore[arg-type]
