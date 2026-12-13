"""Unit tests for src.preprocessing.tokenizer."""

import pytest

from src.preprocessing.tokenizer import tokenize


def test_basic_tokenization() -> None:
    assert tokenize("hello world python") == ["hello", "world", "python"]


def test_numbers_and_alphanumeric_terms() -> None:
    text = "python 3.11 3d x11 486dx2 2026 192.168.1.1"
    assert tokenize(text) == [
        "python",
        "3.11",
        "3d",
        "x11",
        "486dx2",
        "2026",
        "192.168.1.1",
    ]


def test_ignores_empty_tokens_and_whitespace() -> None:
    assert tokenize("") == []
    assert tokenize("   \t\n  ") == []
    assert tokenize(None) == []
    assert tokenize("  alpha   beta  ") == ["alpha", "beta"]


def test_tokenization_is_deterministic() -> None:
    text = "custom hash map bm25 inverted index 3.11"
    first = tokenize(text)
    second = tokenize(text)
    assert first == second


def test_invalid_type_raises_type_error() -> None:
    with pytest.raises(TypeError):
        tokenize(42)  # type: ignore[arg-type]
