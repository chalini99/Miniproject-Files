"""WordNet lemmatization utilities powered by NLTK.

Default Part-of-Speech (POS) strategy:
    Without an external POS tagger, ``lemmatize_tokens`` defaults to WordNet noun
    lemmatization (``pos="n"``), which normalizes plural nouns cleanly while keeping
    execution deterministic and free of pretrained POS-tagging models. Callers may
    explicitly supply any WordNet POS tag (``"n"``, ``"v"``, ``"a"``, ``"r"``, ``"s"``).
"""

from __future__ import annotations

from collections.abc import Sequence

import nltk
from nltk.stem import WordNetLemmatizer

DEFAULT_POS = "n"
VALID_WORDNET_POS: frozenset[str] = frozenset({"n", "v", "a", "r", "s"})
REQUIRED_NLTK_RESOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wordnet", ("corpora/wordnet", "corpora/wordnet.zip")),
    ("omw-1.4", ("corpora/omw-1.4", "corpora/omw-1.4.zip")),
)

_LEMMATIZER = WordNetLemmatizer()


class MissingNLTKResourceError(RuntimeError):
    """Raised when required WordNet / OMW NLTK corpora are unavailable."""


def _resource_exists(candidate_paths: tuple[str, ...]) -> bool:
    """Return True if any candidate NLTK resource path (dir or .zip) is found."""
    for resource_path in candidate_paths:
        try:
            nltk.data.find(resource_path)
            return True
        except LookupError:
            continue
    return False


def verify_wordnet_resources() -> None:
    """Verify that NLTK 'wordnet' and 'omw-1.4' corpora are installed.

    Raises:
        MissingNLTKResourceError: With actionable setup instructions if any
            required corpus is missing. Never falls back to stemming.
    """
    missing: list[str] = [
        package_name
        for package_name, candidate_paths in REQUIRED_NLTK_RESOURCES
        if not _resource_exists(candidate_paths)
    ]

    if missing:
        missing_list = ", ".join(missing)
        raise MissingNLTKResourceError(
            f"Missing required NLTK resource(s) for WordNet lemmatization: {missing_list}.\n"
            "Install them by running:\n"
            "  python scripts/setup_nltk.py\n"
            "or in Python:\n"
            "  import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
        )


def lemmatize_tokens(
    tokens: Sequence[str],
    *,
    pos: str = DEFAULT_POS,
) -> list[str]:
    """Lemmatize tokens using NLTK WordNetLemmatizer.

    Args:
        tokens: Sequence of token strings.
        pos: WordNet part-of-speech tag (default ``"n"`` for nouns).

    Returns:
        List of lemmatized tokens.

    Raises:
        ValueError: If ``pos`` is not a valid WordNet POS tag.
        MissingNLTKResourceError: If ``wordnet`` or ``omw-1.4`` is not installed.
    """
    if pos not in VALID_WORDNET_POS:
        valid = ", ".join(sorted(VALID_WORDNET_POS))
        raise ValueError(f"Invalid WordNet POS '{pos}'. Expected one of: {valid}")

    verify_wordnet_resources()

    if not tokens:
        return []

    return [_LEMMATIZER.lemmatize(token, pos=pos) for token in tokens if token]
