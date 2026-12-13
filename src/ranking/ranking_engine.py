"""Unified lexical ranking engine integrating QueryProcessor, KeywordSearch, TF-IDF, and BM25."""

from __future__ import annotations

from src.indexing import InvertedIndex
from src.ranking.bm25 import DEFAULT_B, DEFAULT_K1, BM25Scorer
from src.ranking.ranking_models import (
    RankedDocument,
    RankingMethod,
    RankingResult,
)
from src.ranking.tfidf import TFIDFScorer
from src.search.keyword_search import KeywordSearchEngine, SearchMode
from src.search.query_processor import QueryProcessor


class RankingEngine:
    """Unified interface for TF-IDF and BM25 ranked lexical retrieval."""

    def __init__(
        self,
        index: InvertedIndex,
        *,
        query_processor: QueryProcessor | None = None,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        self._index = index
        self._query_processor = query_processor or QueryProcessor()
        self._keyword_engine = KeywordSearchEngine(
            index=index,
            query_processor=self._query_processor,
        )
        self._tfidf = TFIDFScorer(index=index)
        self._bm25 = BM25Scorer(index=index, k1=k1, b=b)

    @property
    def tfidf_scorer(self) -> TFIDFScorer:
        """Return underlying TF-IDF scorer instance."""
        return self._tfidf

    @property
    def bm25_scorer(self) -> BM25Scorer:
        """Return underlying BM25 scorer instance."""
        return self._bm25

    def search(
        self,
        query: str | None,
        *,
        ranking: str | RankingMethod = RankingMethod.BM25,
        mode: str | SearchMode = SearchMode.OR,
        limit: int | None = None,
    ) -> RankingResult:
        """Execute ranked search over candidate documents retrieved from postings.

        Args:
            query: Raw user search query.
            ranking: ``'tfidf'`` or ``'bm25'``.
            mode: Candidate selection mode (``'OR'`` or ``'AND'``).
            limit: Optional maximum number of top ranked documents to return.

        Returns:
            ``RankingResult`` sorted by descending relevance score with
            lexicographical ``doc_id`` tie-breaking.
        """
        method = RankingMethod.parse(ranking)
        search_mode = SearchMode.parse(mode)
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1 when specified.")

        processed = self._query_processor.process(query)
        if processed.is_empty:
            return RankingResult(
                original_query=processed.original_query,
                normalized_query=processed.normalized_query,
                query_terms=(),
                method=method,
                mode=search_mode,
                total_results=0,
                results=(),
            )

        # Reuse KeywordSearchEngine for postings-based candidate retrieval (OR / AND).
        candidate_response = self._keyword_engine.search(query, mode=search_mode)
        if candidate_response.total_results == 0:
            return RankingResult(
                original_query=processed.original_query,
                normalized_query=processed.normalized_query,
                query_terms=processed.unique_terms,
                method=method,
                mode=search_mode,
                total_results=0,
                results=(),
            )

        candidate_ids = (
            None
            if search_mode is SearchMode.OR
            else [item.doc_id for item in candidate_response.results]
        )

        scorer = self._tfidf if method is RankingMethod.TFIDF else self._bm25
        scored_items = scorer.score_query(
            processed.unique_terms,
            candidate_doc_ids=candidate_ids,
        )

        ranked_docs: list[RankedDocument] = []
        for doc_id, score, contributions in scored_items:
            record = self._index.get_document_record(doc_id)
            category = None if record is None else record.category
            matched_terms = tuple(contrib.term for contrib in contributions)
            ranked_docs.append(
                RankedDocument(
                    doc_id=doc_id,
                    category=category,
                    score=score,
                    matched_terms=matched_terms,
                    term_contributions=contributions,
                    original_query=processed.original_query,
                )
            )

        ranked_docs.sort(key=lambda doc: (-doc.score, doc.doc_id))
        total_results = len(ranked_docs)
        sliced = ranked_docs if limit is None else ranked_docs[:limit]

        return RankingResult(
            original_query=processed.original_query,
            normalized_query=processed.normalized_query,
            query_terms=processed.unique_terms,
            method=method,
            mode=search_mode,
            total_results=total_results,
            results=tuple(sliced),
        )
