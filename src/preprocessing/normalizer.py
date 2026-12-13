"""Deterministic text normalization utilities for MINISEARCH AI."""

from __future__ import annotations

import re
import unicodedata

URL_PATTERN = re.compile(
    r"(?:https?://|ftp://|www\.)\S+",
    flags=re.IGNORECASE,
)
EMAIL_PATTERN = re.compile(
    r"\b[a-z0-9._%+-]+@[a-z0-9.-]+(?:\.[a-z]{2,})?\b",
    flags=re.IGNORECASE,
)
# Replace underscores and non-word punctuation/symbols with spaces, while
# preserving dots strictly bounded by digits (e.g., "3.11", "192.168.1.1").
PUNCTUATION_PATTERN = re.compile(r"(?<!\d)\.|\.(?!\d)|[^\w\s.]|_")
WHITESPACE_PATTERN = re.compile(r"\s+")


def _coerce_and_sanitize_text(text: str | bytes | None) -> str:
    """Safely convert supported raw inputs to a valid UTF-8 Python str."""
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    elif not isinstance(text, str):
        raise TypeError(f"Expected str, bytes, or None; got {type(text).__name__}")

    # Replace any lone surrogates before Unicode normalization.
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _strip_control_chars(text: str) -> str:
    """Replace Unicode control and format characters with spaces."""
    return "".join(
        " " if unicodedata.category(ch) in {"Cc", "Cf"} else ch for ch in text
    )


def normalize_text(
    text: str | bytes | None,
    *,
    lowercase: bool = True,
    remove_urls: bool = True,
    remove_emails: bool = True,
) -> str:
    """Normalize raw text deterministically while preserving alphanumeric terms.

    Steps:
        1. Handle ``None``, ``bytes``, empty strings, and lone surrogates safely.
        2. Apply Unicode NFKC normalization and strip control/format characters.
        3. Lowercase text (when ``lowercase=True``).
        4. Remove URLs and email addresses (when enabled).
        5. Replace punctuation and special characters with spaces while keeping
           alphanumeric characters and numeric decimal/version dots (e.g. ``3.11``).
        6. Collapse repeated whitespace and trim leading/trailing spaces.
    """
    cleaned = _coerce_and_sanitize_text(text)
    if not cleaned:
        return ""

    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = _strip_control_chars(cleaned)

    if lowercase:
        cleaned = cleaned.lower()

    if remove_urls:
        cleaned = URL_PATTERN.sub(" ", cleaned)

    if remove_emails:
        cleaned = EMAIL_PATTERN.sub(" ", cleaned)

    cleaned = PUNCTUATION_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned
