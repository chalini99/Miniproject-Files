"""Unit tests for src.preprocessing.stopwords."""

from src.preprocessing.stopwords import (
    DEFAULT_STOPWORDS,
    get_stopwords,
    remove_stopwords,
)


def test_stopword_removal_enabled() -> None:
    tokens = ["the", "quick", "brown", "fox", "is", "in", "the", "system"]
    assert remove_stopwords(tokens, enabled=True) == [
        "quick",
        "brown",
        "fox",
        "system",
    ]


def test_stopword_removal_disabled_preserves_tokens() -> None:
    tokens = ["the", "quick", "fox", "and", "dog"]
    result = remove_stopwords(tokens, enabled=False)
    assert result == tokens
    assert result is not tokens


def test_technical_terms_are_preserved() -> None:
    technical = ["windows", "mac", "ibm", "pc", "system", "data", "file", "code", "x11"]
    assert remove_stopwords(technical, enabled=True) == technical


def test_custom_stopwords_and_empty_input() -> None:
    assert remove_stopwords([]) == []
    custom = get_stopwords(["customstop"])
    assert "customstop" in custom
    assert "the" in DEFAULT_STOPWORDS
    assert remove_stopwords(["the", "customstop", "search"], stopwords=custom) == [
        "search"
    ]
