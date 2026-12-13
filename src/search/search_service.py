"""Unified search facade coordinating query processing, retrieval, ranking, and formatting."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

from src.indexing import InvertedIndex, load_index
from src.search.keyword_search import KeywordSearchEngine, SearchMode
from src.search.query_processor import QueryProcessor
from src.search.search_models import (
    ScoreExplanation,
    SearchRequest,
    UnifiedRankingMethod,
    UnifiedSearchItem,
    UnifiedSearchResponse,
    format_unified_search_response,
)

if TYPE_CHECKING:
    from src.ranking import RankingEngine

DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

KEYWORD_FORMULA_SUMMARY = (
    "Boolean postings retrieval sorted by "
    "(-matched_term_count, -total_term_frequency, doc_id)"
)
TFIDF_FORMULA_SUMMARY = (
    "Score(d, q) = sum(TF-IDF(t, d) * IDF(t)) where TF(t, d) = f(t, d) / max(1, |d|) "
    "and IDF(t) = log((N + 1) / (DF(t) + 1)) + 1"
)
BM25_FORMULA_SUMMARY = (
    "BM25(d, q) = sum(IDF(t) * [f(t, d) * (k1 + 1)] / "
    "[f(t, d) + k1 * (1 - b + b * |d| / avgdl)])"
)


class UnifiedSearchService:
    """Single reusable facade over MINISEARCH AI's lexical search and ranking modules."""

    def __init__(
        self,
        index: InvertedIndex,
        *,
        query_processor: QueryProcessor | None = None,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> None:
        from src.ranking import RankingEngine

        self._index = index
        self._query_processor = query_processor or QueryProcessor()
        self._keyword_engine = KeywordSearchEngine(
            index=index,
            query_processor=self._query_processor,
        )
        self._ranking_engine = RankingEngine(
            index=index,
            query_processor=self._query_processor,
            k1=k1,
            b=b,
        )

    @classmethod
    def from_index_file(
        cls,
        index_path: Path,
        *,
        query_processor: QueryProcessor | None = None,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ) -> UnifiedSearchService:
        """Load an ``InvertedIndex`` once from disk and construct the unified service."""
        index = load_index(index_path)
        return cls(index=index, query_processor=query_processor, k1=k1, b=b)

    @property
    def index(self) -> InvertedIndex:
        """Return the underlying ``InvertedIndex``."""
        return self._index

    @property
    def query_processor(self) -> QueryProcessor:
        """Return the shared ``QueryProcessor``."""
        return self._query_processor

    @property
    def keyword_engine(self) -> KeywordSearchEngine:
        """Return the underlying ``KeywordSearchEngine``."""
        return self._keyword_engine

    @property
    def ranking_engine(self) -> RankingEngine:
        """Return the underlying ``RankingEngine``."""
        return self._ranking_engine

    def search(
        self,
        request_or_query: SearchRequest | str | None,
        *,
        mode: str | SearchMode = SearchMode.OR,
        ranking: str | UnifiedRankingMethod = UnifiedRankingMethod.NONE,
        limit: int | None = None,
    ) -> UnifiedSearchResponse:
        """Execute a search using either a ``SearchRequest`` or inline parameters."""
        if isinstance(request_or_query, SearchRequest):
            request = request_or_query
        else:
            request = SearchRequest(
                query=request_or_query,
                mode=mode,
                ranking=ranking,
                limit=limit,
            )

        assert isinstance(request.mode, SearchMode)
        assert isinstance(request.ranking, UnifiedRankingMethod)

        start = time.perf_counter()
        processed = self._query_processor.process(request.query)

        if request.ranking is UnifiedRankingMethod.NONE:
            response = self._execute_unranked(request, processed.unique_terms, start)
            return response

        return self._execute_ranked(request, start)

    def _execute_unranked(
        self,
        request: SearchRequest,
        unique_terms: tuple[str, ...],
        start_time: float,
    ) -> UnifiedSearchResponse:
        assert isinstance(request.mode, SearchMode)
        assert isinstance(request.ranking, UnifiedRankingMethod)

        keyword_response = self._keyword_engine.search(
            request.query,
            mode=request.mode,
            limit=request.limit,
        )

        items: list[UnifiedSearchItem] = []
        mode_params = (("mode", request.mode.value),)

        for result in keyword_response.results:
            term_freqs = tuple(
                (term, self._index.get_term_frequency(term, result.doc_id))
                for term in result.matched_terms
            )
            explanation = ScoreExplanation(
                algorithm="keyword_frequency",
                formula_summary=KEYWORD_FORMULA_SUMMARY,
                term_details=(),
                parameters=mode_params,
            )
            items.append(
                UnifiedSearchItem(
                    doc_id=result.doc_id,
                    category=result.category,
                    matched_terms=result.matched_terms,
                    term_frequencies=term_freqs,
                    total_term_frequency=result.total_term_frequency,
                    score=None,
                    explanation=explanation,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return UnifiedSearchResponse(
            original_query=keyword_response.original_query,
            normalized_query=keyword_response.normalized_query,
            processed_terms=unique_terms,
            mode=request.mode,
            ranking=request.ranking,
            total_matches=keyword_response.total_results,
            results=tuple(items),
            execution_time_ms=elapsed_ms,
            explanation_summary=KEYWORD_FORMULA_SUMMARY,
        )

    def _execute_ranked(
        self,
        request: SearchRequest,
        start_time: float,
    ) -> UnifiedSearchResponse:
        from src.ranking import RankingMethod

        assert isinstance(request.mode, SearchMode)
        assert isinstance(request.ranking, UnifiedRankingMethod)

        ranking_method = (
            RankingMethod.TFIDF
            if request.ranking is UnifiedRankingMethod.TFIDF
            else RankingMethod.BM25
        )

        ranked_response = self._ranking_engine.search(
            request.query,
            ranking=ranking_method,
            mode=request.mode,
            limit=request.limit,
        )

        if ranking_method is RankingMethod.TFIDF:
            formula_summary = TFIDF_FORMULA_SUMMARY
            params: tuple[tuple[str, str], ...] = (
                ("mode", request.mode.value),
                ("total_docs", str(self._index.get_document_count())),
            )
        else:
            bm25 = self._ranking_engine.bm25_scorer
            formula_summary = BM25_FORMULA_SUMMARY
            params = (
                ("mode", request.mode.value),
                ("k1", f"{bm25.k1}"),
                ("b", f"{bm25.b}"),
                ("avgdl", f"{bm25.avgdl:.4f}"),
                ("total_docs", str(self._index.get_document_count())),
            )

        items: list[UnifiedSearchItem] = []
        for ranked_doc in ranked_response.results:
            term_freqs = tuple(
                (contrib.term, contrib.term_frequency)
                for contrib in ranked_doc.term_contributions
            )
            total_tf = sum(tf for _, tf in term_freqs)
            explanation = ScoreExplanation(
                algorithm=ranking_method.value,
                formula_summary=formula_summary,
                term_details=ranked_doc.term_contributions,
                parameters=params,
            )
            items.append(
                UnifiedSearchItem(
                    doc_id=ranked_doc.doc_id,
                    category=ranked_doc.category,
                    matched_terms=ranked_doc.matched_terms,
                    term_frequencies=term_freqs,
                    total_term_frequency=total_tf,
                    score=ranked_doc.score,
                    explanation=explanation,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        return UnifiedSearchResponse(
            original_query=ranked_response.original_query,
            normalized_query=ranked_response.normalized_query,
            processed_terms=ranked_response.query_terms,
            mode=request.mode,
            ranking=request.ranking,
            total_matches=ranked_response.total_results,
            results=tuple(items),
            execution_time_ms=elapsed_ms,
            explanation_summary=formula_summary,
        )

    @staticmethod
    def format_response(response: UnifiedSearchResponse) -> str:
        """Render a ``UnifiedSearchResponse`` using the standardized formatter."""
        return format_unified_search_response(response)
