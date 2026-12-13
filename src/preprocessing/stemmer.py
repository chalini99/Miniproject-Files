"""Porter stemming utilities powered by NLTK."""

from __future__ import annotations

from collections.abc import Sequence

from nltk.stem import PorterStemmer

_PORTER_STEMMER = PorterStemmer()


def stem_tokens(tokens: Sequence[str]) -> list[str]:
    """Apply NLTK's Porter stemmer to a sequence of tokens.

    Args:
        tokens: Sequence of token strings.

    Returns:
        List of stemmed tokens. Empty input returns an empty list.
    """
    if not tokens:
        return []

    return [_PORTER_STEMMER.stem(token) for token in tokens if token]
