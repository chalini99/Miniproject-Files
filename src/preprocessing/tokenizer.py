"""Deterministic rule-based tokenization utilities for MINISEARCH AI."""

from __future__ import annotations

import re

# Matches multi-part dotted numbers (e.g., 3.11, 192.168.1.1) or alphanumeric
# word tokens without underscores (e.g., "python3", "3d", "x11", "486dx2").
TOKEN_PATTERN = re.compile(r"\d+(?:\.\d+)+(?!\w)|[^\W_]+")


def tokenize(text: str | None) -> list[str]:
    """Split normalized text into deterministic non-empty tokens.

    Args:
        text: Input string (typically produced by ``normalize_text``).

    Returns:
        List of non-empty tokens preserving order, numbers, and alphanumeric terms.
    """
    if text is None:
        return []
    if not isinstance(text, str):
        raise TypeError(f"Expected str or None; got {type(text).__name__}")
    if not text.strip():
        return []

    return [token for token in TOKEN_PATTERN.findall(text) if token]
