"""Unit tests for src.preprocessing.lemmatizer."""

import nltk
import pytest

from src.preprocessing.lemmatizer import (
    DEFAULT_POS,
    MissingNLTKResourceError,
    lemmatize_tokens,
)


def test_wordnet_lemmatization_default_noun_pos() -> None:
    assert DEFAULT_POS == "n"
    tokens = ["cars", "boxes", "geese", "studies"]
    assert lemmatize_tokens(tokens) == ["car", "box", "goose", "study"]


def test_wordnet_lemmatization_explicit_pos() -> None:
    assert lemmatize_tokens(["running", "ran"], pos="v") == ["run", "run"]
    assert lemmatize_tokens(["better"], pos="a") == ["good"]


def test_lemmatizer_empty_list() -> None:
    assert lemmatize_tokens([]) == []


def test_invalid_pos_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Invalid WordNet POS"):
        lemmatize_tokens(["cars"], pos="invalid")


def test_missing_nltk_resource_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_lookup_error(resource_path: str) -> str:
        raise LookupError(f"Simulated missing resource: {resource_path}")

    monkeypatch.setattr(nltk.data, "find", _raise_lookup_error)

    with pytest.raises(MissingNLTKResourceError, match="scripts/setup_nltk.py"):
        lemmatize_tokens(["cars"])
