"""Keyword search engine backed by the custom HashMap-based InvertedIndex."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from src.indexing import HashMap, InvertedIndex
from src.search.query_processor import ProcessedQuery, QueryProcessor


class SearchMode(StrEnum):
    """Supported Boolean multi-term matching modes."""

    AND = "AND"
    OR = "OR"

    @classmethod
    def parse(cls, value: str | SearchMode) -> SearchMode:
        """Parse a case-insensitive mode string into a SearchMode."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"Search mode must be str or SearchMode, got {type(value).__name__}.")
        normalized = value.strip().upper()
        try:
            return cls(normalized)
        except ValueError as exc:
            raise ValueError(
                f"Unsupported search mode {value!r}. Expected 'AND' or 'OR'."
            ) from exc


@dataclass(frozen=True)
class SearchResult:
    """Single matched document returned by keyword search."""

    doc_id: str
    category: str | None
    matched_terms: tuple[str, ...]
    total_term_frequency: int
    original_query: str


@dataclass(frozen=True)
class SearchResponse:
    """Complete search output including query metadata and matched results."""

    original_query: str
    normalized_query: str
    query_terms: tuple[str, ...]
    mode: SearchMode
    total_results: int
    results: tuple[SearchResult, ...]


class _MatchAccumulator:
    """Mutable per-document accumulator used during OR/AND postings aggregation."""

    __slots__ = ("matched_terms", "total_tf")

    def __init__(self, term: str, tf: int) -> None:
        self.matched_terms: list[str] = [term]
        self.total_tf: int = tf

    def add_match(self, term: str, tf: int) -> None:
        self.matched_terms.append(term)
        self.total_tf += tf


class KeywordSearchEngine:
    """Deterministic keyword search over a custom InvertedIndex.

    Supports exact single-term lookup, multi-term OR union, and multi-term AND
    intersection without scanning the full corpus.
    """

    def __init__(
        self,
        index: InvertedIndex,
        query_processor: QueryProcessor | None = None,
    ) -> None:
        self._index = index
        self._query_processor = query_processor or QueryProcessor()

    def search(
        self,
        query: str | None,
        *,
        mode: str | SearchMode = SearchMode.OR,
        limit: int | None = None,
    ) -> SearchResponse:
        """Execute a keyword search query in ``AND`` or ``OR`` mode.

        Args:
            query: Raw user query string.
            mode: ``'OR'`` (any query term matches) or ``'AND'`` (all query terms match).
            limit: Optional maximum number of results to include in ``results``.

        Returns:
            ``SearchResponse`` containing deterministically ordered ``SearchResult`` items.
        """
        search_mode = SearchMode.parse(mode)
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1 when specified.")

        processed: ProcessedQuery = self._query_processor.process(query)
        if processed.is_empty:
            return SearchResponse(
                original_query=processed.original_query,
                normalized_query=processed.normalized_query,
                query_terms=(),
                mode=search_mode,
                total_results=0,
                results=(),
            )

        if search_mode is SearchMode.AND:
            matched = self._search_and(processed)
        else:
            matched = self._search_or(processed)

        # Deterministic ordering: more matched query terms first, then higher
        # total matching term frequency, then lexicographical doc_id.
        matched.sort(
            key=lambda item: (
                -len(item.matched_terms),
                -item.total_term_frequency,
                item.doc_id,
            )
        )

        total_results = len(matched)
        sliced = matched if limit is None else matched[:limit]

        return SearchResponse(
            original_query=processed.original_query,
            normalized_query=processed.normalized_query,
            query_terms=processed.unique_terms,
            mode=search_mode,
            total_results=total_results,
            results=tuple(sliced),
        )

    def search_exact(
        self,
        query: str | None,
        *,
        limit: int | None = None,
    ) -> SearchResponse:
        """Search for an exact single-term query (or multi-term AND match)."""
        return self.search(query, mode=SearchMode.AND, limit=limit)

    def _build_result(
        self,
        doc_id: str,
        matched_terms: list[str],
        total_tf: int,
        original_query: str,
    ) -> SearchResult:
        record = self._index.get_document_record(doc_id)
        category = None if record is None else record.category
        return SearchResult(
            doc_id=doc_id,
            category=category,
            matched_terms=tuple(matched_terms),
            total_term_frequency=total_tf,
            original_query=original_query,
        )

    def _search_or(self, processed: ProcessedQuery) -> list[SearchResult]:
        """Retrieve documents containing at least one preprocessed query term."""
        accumulators: HashMap[_MatchAccumulator] = HashMap[_MatchAccumulator](
            initial_capacity=64
        )

        for term in processed.unique_terms:
            postings = self._index.get_postings(term)
            for posting in postings:
                existing = accumulators.get(posting.doc_id)
                if existing is None:
                    accumulators.put(
                        posting.doc_id,
                        _MatchAccumulator(term=term, tf=posting.term_frequency),
                    )
                else:
                    existing.add_match(term=term, tf=posting.term_frequency)

        return [
            self._build_result(
                doc_id=doc_id,
                matched_terms=acc.matched_terms,
                total_tf=acc.total_tf,
                original_query=processed.original_query,
            )
            for doc_id, acc in accumulators.items()
        ]

    def _search_and(self, processed: ProcessedQuery) -> list[SearchResult]:
        """Retrieve documents containing ALL preprocessed query terms.

        Starts from the query term with the smallest document frequency to
        minimize candidate evaluations, then verifies remaining terms in O(1)
        average time via ``get_term_frequency``.
        """
        terms = processed.unique_terms
        if not terms:
            return []

        df_by_term = [
            (self._index.get_document_frequency(term), term) for term in terms
        ]
        # Short-circuit immediately if any required term is absent from the index.
        if any(df == 0 for df, _ in df_by_term):
            return []

        df_by_term.sort(key=lambda pair: (pair[0], pair[1]))
        rarest_term = df_by_term[0][1]
        remaining_terms = [term for term in terms if term != rarest_term]

        results: list[SearchResult] = []
        for posting in self._index.get_postings(rarest_term):
            doc_id = posting.doc_id
            total_tf = posting.term_frequency
            matched_all = True

            for other_term in remaining_terms:
                other_tf = self._index.get_term_frequency(other_term, doc_id)
                if other_tf == 0:
                    matched_all = False
                    break
                total_tf += other_tf

            if matched_all:
                results.append(
                    self._build_result(
                        doc_id=doc_id,
                        matched_terms=list(terms),
                        total_tf=total_tf,
                        original_query=processed.original_query,
                    )
                )

        return results
