"""Query processing utilities consistent with Phase 2 preprocessing."""

from __future__ import annotations

from dataclasses import dataclass

from src.preprocessing import PreprocessingConfig, preprocess_text


@dataclass(frozen=True)
class ProcessedQuery:
    """Structured representation of a preprocessed user search query."""

    original_query: str
    normalized_query: str
    tokens: tuple[str, ...]
    unique_terms: tuple[str, ...]

    @property
    def is_empty(self) -> bool:
        """Return True if no searchable terms remain after preprocessing."""
        return len(self.unique_terms) == 0


class QueryProcessor:
    """Preprocess user queries using the exact Phase 2 normalization and stopwords."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        if config is not None:
            self._config = config
        else:
            # Match index_builder's filtered_tokens pipeline without stemming/lemmatization.
            self._config = PreprocessingConfig(
                apply_stemming=False,
                apply_lemmatization=False,
            )

    def process(self, raw_query: str | None) -> ProcessedQuery:
        """Normalize, tokenize, and stopword-filter ``raw_query`` deterministically.

        Args:
            raw_query: User search query string (or None).

        Returns:
            ``ProcessedQuery`` preserving ``original_query``, ``normalized_query``,
            ``tokens`` (filtered tokens in order), and ``unique_terms``
            (order-preserving deduplicated terms for index lookup).
        """
        if raw_query is not None and not isinstance(raw_query, str):
            raise TypeError(
                f"Query must be str or None, got {type(raw_query).__name__}."
            )

        original_query = "" if raw_query is None else raw_query
        if not original_query.strip():
            return ProcessedQuery(
                original_query=original_query,
                normalized_query="",
                tokens=(),
                unique_terms=(),
            )

        result = preprocess_text(original_query, config=self._config)
        filtered_tokens = tuple(result.filtered_tokens)

        seen: set[str] = set()
        unique_terms: list[str] = []
        for token in filtered_tokens:
            if token not in seen:
                seen.add(token)
                unique_terms.append(token)

        return ProcessedQuery(
            original_query=original_query,
            normalized_query=result.normalized_text,
            tokens=filtered_tokens,
            unique_terms=tuple(unique_terms),
        )
