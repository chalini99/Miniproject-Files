"""Documented English stop-word list and filtering utilities for MINISEARCH AI."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from collections.abc import Set as AbstractSet

# Curated list of English grammatical function words (articles, pronouns,
# prepositions, conjunctions, auxiliary/modal verbs, and common determiners).
# Domain and technical terms (e.g., "system", "data", "file", "windows", "mac",
# "code", "network", "computer", "use") are intentionally excluded so they are
# preserved for search and ranking.
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "after",
        "again",
        "against",
        "all",
        "am",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "below",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "doing",
        "down",
        "during",
        "each",
        "few",
        "for",
        "from",
        "further",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "itself",
        "just",
        "me",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "now",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def get_stopwords(extra_stopwords: Iterable[str] | None = None) -> frozenset[str]:
    """Return the documented English stop-word set, optionally extended."""
    if not extra_stopwords:
        return DEFAULT_STOPWORDS
    normalized_extras = {word.strip().lower() for word in extra_stopwords if word.strip()}
    return DEFAULT_STOPWORDS | frozenset(normalized_extras)


def remove_stopwords(
    tokens: Sequence[str],
    *,
    enabled: bool = True,
    stopwords: AbstractSet[str] | None = None,
) -> list[str]:
    """Filter stop words from a token sequence while preserving order.

    Args:
        tokens: Sequence of input tokens.
        enabled: When False, returns a shallow copy of ``tokens`` unchanged.
        stopwords: Optional custom stop-word set; defaults to ``DEFAULT_STOPWORDS``.

    Returns:
        Filtered list of tokens.
    """
    if not tokens:
        return []
    if not enabled:
        return [token for token in tokens if token]

    active_stopwords = DEFAULT_STOPWORDS if stopwords is None else stopwords
    return [
        token
        for token in tokens
        if token and token.lower() not in active_stopwords
    ]
