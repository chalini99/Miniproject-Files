"""Unit tests for src.preprocessing.stemmer."""

from src.preprocessing.stemmer import stem_tokens


def test_porter_stemming() -> None:
    tokens = ["running", "runs", "connected", "connections", "retrieval"]
    assert stem_tokens(tokens) == ["run", "run", "connect", "connect", "retriev"]


def test_stemmer_empty_list() -> None:
    assert stem_tokens([]) == []
