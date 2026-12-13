"""Hybrid search coordinator combining BM25 lexical retrieval and FAISS semantic search."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Protocol

from src.hybrid.fusion import (
    FusedCandidate,
    RankedCandidate,
    reciprocal_rank_fusion,
    weighted_reciprocal_rank_fusion,
)
from src.hybrid.hybrid_models import (
    HybridMode,
    HybridSearchItem,
    HybridSearchRequest,
    HybridSearchResponse,
    RetrievalContribution,
    format_hybrid_response,
)
from src.indexing import load_index
from src.ranking import (
    DEFAULT_B,
    DEFAULT_K1,
    RankingEngine,
    RankingMethod,
    RankingResult,
)
from src.search import SearchMode

if TYPE_CHECKING:
    from src.semantic.semantic_models import SemanticSearchResponse


class LexicalRankingRetriever(Protocol):
    """Protocol for BM25 lexical retrieval (real ``RankingEngine`` or test mock)."""

    def search(
        self,
        query: str | None,
        *,
        ranking: str | RankingMethod = RankingMethod.BM25,
        mode: str | SearchMode = SearchMode.OR,
        limit: int | None = None,
    ) -> RankingResult: ...


class SemanticRetriever(Protocol):
    """Protocol for semantic retrieval (real ``SemanticSearchService`` or test mock)."""

    def search(
        self,
        query: str | None,
        *,
        top_k: int = 5,
    ) -> SemanticSearchResponse: ...


class _LazySemanticRetriever:
    """Load semantic dependencies once, when the first semantic query arrives."""

    def __init__(self, service_factory: Callable[[], SemanticRetriever]) -> None:
        self._service_factory = service_factory
        self._service: SemanticRetriever | None = None
        self._lock = Lock()

    def _get_service(self) -> SemanticRetriever:
        if self._service is None:
            with self._lock:
                if self._service is None:
                    self._service = self._service_factory()
        return self._service

    def search(self, query: str | None, *, top_k: int = 5) -> SemanticSearchResponse:
        return self._get_service().search(query, top_k=top_k)


class HybridSearchService:
    """Independent hybrid search service integrating BM25, Semantic FAISS, and RRF."""

    def __init__(
        self,
        lexical_engine: LexicalRankingRetriever,
        semantic_service: SemanticRetriever,
    ) -> None:
        self._lexical_engine = lexical_engine
        self._semantic_service = semantic_service

    @classmethod
    def from_artifacts(
        cls,
        *,
        inverted_index_path: Path,
        faiss_index_path: Path,
        faiss_metadata_path: Path,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
        lazy_semantic: bool = False,
    ) -> HybridSearchService:
        """Load artifacts, optionally deferring semantic setup until it is needed."""
        inverted_index = load_index(inverted_index_path)
        ranking_engine = RankingEngine(index=inverted_index, k1=k1, b=b)

        def load_semantic_service() -> SemanticRetriever:
            # Keep FAISS and Sentence-Transformers out of BM25-only CLI startup.
            from src.semantic.semantic_search import SemanticSearchService

            return SemanticSearchService.from_artifacts(
                faiss_index_path,
                faiss_metadata_path,
            )

        semantic_service: SemanticRetriever
        if lazy_semantic:
            semantic_service = _LazySemanticRetriever(load_semantic_service)
        else:
            semantic_service = load_semantic_service()
        return cls(lexical_engine=ranking_engine, semantic_service=semantic_service)

    @property
    def lexical_engine(self) -> LexicalRankingRetriever:
        """Return configured lexical ranking engine."""
        return self._lexical_engine

    @property
    def semantic_service(self) -> SemanticRetriever:
        """Return configured semantic search service."""
        return self._semantic_service

    def search(
        self,
        request_or_query: HybridSearchRequest | str | None,
        *,
        mode: HybridMode | str = HybridMode.HYBRID,
        top_k: int = 10,
        rrf_k: float = 60,
        lexical_weight: float = 0.5,
        semantic_weight: float = 0.5,
        candidate_k: int | None = None,
    ) -> HybridSearchResponse:
        """Execute BM25-only, semantic-only, standard RRF, or weighted RRF search."""
        if isinstance(request_or_query, HybridSearchRequest):
            request = request_or_query
        else:
            request = HybridSearchRequest(
                query=request_or_query,
                mode=mode,
                top_k=top_k,
                rrf_k=rrf_k,
                lexical_weight=lexical_weight,
                semantic_weight=semantic_weight,
                candidate_k=candidate_k,
            )

        assert isinstance(request.mode, HybridMode)
        original_query = "" if request.query is None else request.query

        if not original_query.strip():
            return HybridSearchResponse(
                original_query=original_query,
                mode=request.mode,
                top_k=request.top_k,
                rrf_k=request.rrf_k,
                lexical_weight=request.lexical_weight,
                semantic_weight=request.semantic_weight,
                total_candidates=0,
                results=(),
                bm25_time_ms=0.0,
                semantic_time_ms=0.0,
                fusion_time_ms=0.0,
                execution_time_ms=0.0,
            )

        total_start = time.perf_counter()

        if request.mode is HybridMode.BM25:
            return self._run_bm25_only(request, original_query, total_start)
        if request.mode is HybridMode.SEMANTIC:
            return self._run_semantic_only(request, original_query, total_start)
        return self._run_hybrid_rrf(request, original_query, total_start)

    def _run_bm25_only(
        self,
        request: HybridSearchRequest,
        original_query: str,
        total_start: float,
    ) -> HybridSearchResponse:
        assert isinstance(request.mode, HybridMode)
        t0 = time.perf_counter()
        bm25_res = self._lexical_engine.search(
            original_query,
            ranking=RankingMethod.BM25,
            mode=SearchMode.OR,
            limit=request.top_k,
        )
        bm25_ms = (time.perf_counter() - t0) * 1000.0

        items: list[HybridSearchItem] = []
        for rank, doc in enumerate(bm25_res.results, start=1):
            contributions = (
                RetrievalContribution(
                    method="bm25",
                    rank=rank,
                    raw_score=doc.score,
                    rrf_score=0.0,
                    weight=1.0,
                    weighted_contribution=doc.score,
                ),
            )
            items.append(
                HybridSearchItem(
                    doc_id=doc.doc_id,
                    category=doc.category,
                    final_score=doc.score,
                    final_rank=rank,
                    bm25_rank=rank,
                    bm25_score=doc.score,
                    semantic_rank=None,
                    semantic_similarity=None,
                    retrieved_by=("bm25",),
                    contributions=contributions,
                    original_query=original_query,
                )
            )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        return HybridSearchResponse(
            original_query=original_query,
            mode=request.mode,
            top_k=request.top_k,
            rrf_k=request.rrf_k,
            lexical_weight=request.lexical_weight,
            semantic_weight=request.semantic_weight,
            total_candidates=bm25_res.total_results,
            results=tuple(items),
            bm25_time_ms=bm25_ms,
            semantic_time_ms=0.0,
            fusion_time_ms=0.0,
            execution_time_ms=total_ms,
        )

    def _run_semantic_only(
        self,
        request: HybridSearchRequest,
        original_query: str,
        total_start: float,
    ) -> HybridSearchResponse:
        assert isinstance(request.mode, HybridMode)
        t0 = time.perf_counter()
        sem_res = self._semantic_service.search(original_query, top_k=request.top_k)
        sem_ms = (time.perf_counter() - t0) * 1000.0

        items: list[HybridSearchItem] = []
        for hit in sem_res.results:
            contributions = (
                RetrievalContribution(
                    method="semantic",
                    rank=hit.rank,
                    raw_score=hit.score,
                    rrf_score=0.0,
                    weight=1.0,
                    weighted_contribution=hit.score,
                ),
            )
            items.append(
                HybridSearchItem(
                    doc_id=hit.doc_id,
                    category=hit.category,
                    final_score=hit.score,
                    final_rank=hit.rank,
                    bm25_rank=None,
                    bm25_score=None,
                    semantic_rank=hit.rank,
                    semantic_similarity=hit.score,
                    retrieved_by=("semantic",),
                    contributions=contributions,
                    original_query=original_query,
                )
            )

        total_ms = (time.perf_counter() - total_start) * 1000.0
        return HybridSearchResponse(
            original_query=original_query,
            mode=request.mode,
            top_k=request.top_k,
            rrf_k=request.rrf_k,
            lexical_weight=request.lexical_weight,
            semantic_weight=request.semantic_weight,
            total_candidates=len(sem_res.results),
            results=tuple(items),
            bm25_time_ms=0.0,
            semantic_time_ms=sem_ms,
            fusion_time_ms=0.0,
            execution_time_ms=total_ms,
            semantic_embedding_time_ms=sem_res.query_embedding_time_ms,
            semantic_normalization_time_ms=sem_res.normalization_time_ms,
            semantic_faiss_time_ms=sem_res.vector_search_time_ms,
            semantic_model_initialization_time_ms=sem_res.model_initialization_time_ms,
        )

    def _run_hybrid_rrf(
        self,
        request: HybridSearchRequest,
        original_query: str,
        total_start: float,
    ) -> HybridSearchResponse:
        assert isinstance(request.mode, HybridMode)
        pool_k = (
            request.candidate_k
            if request.candidate_k is not None
            else max(request.top_k * 3, 50)
        )

        t_bm25 = time.perf_counter()
        bm25_res = self._lexical_engine.search(
            original_query,
            ranking=RankingMethod.BM25,
            mode=SearchMode.OR,
            limit=pool_k,
        )
        bm25_ms = (time.perf_counter() - t_bm25) * 1000.0

        t_sem = time.perf_counter()
        sem_res = self._semantic_service.search(original_query, top_k=pool_k)
        sem_ms = (time.perf_counter() - t_sem) * 1000.0

        bm25_candidates = [
            RankedCandidate(
                doc_id=doc.doc_id,
                rank=rank,
                score=doc.score,
                category=doc.category,
            )
            for rank, doc in enumerate(bm25_res.results, start=1)
        ]
        semantic_candidates = [
            RankedCandidate(
                doc_id=hit.doc_id,
                rank=hit.rank,
                score=hit.score,
                category=hit.category,
            )
            for hit in sem_res.results
        ]

        t_fuse = time.perf_counter()
        if request.mode is HybridMode.HYBRID:
            fused = reciprocal_rank_fusion(
                bm25_candidates,
                semantic_candidates,
                k=request.rrf_k,
            )
            lex_w = 1.0
            sem_w = 1.0
        else:
            fused = weighted_reciprocal_rank_fusion(
                bm25_candidates,
                semantic_candidates,
                k=request.rrf_k,
                lexical_weight=request.lexical_weight,
                semantic_weight=request.semantic_weight,
            )
            lex_w = request.lexical_weight
            sem_w = request.semantic_weight
        fusion_ms = (time.perf_counter() - t_fuse) * 1000.0

        items = [
            self._to_hybrid_item(
                candidate=cand,
                lexical_weight=lex_w,
                semantic_weight=sem_w,
                original_query=original_query,
            )
            for cand in fused[: request.top_k]
        ]

        total_ms = (time.perf_counter() - total_start) * 1000.0
        return HybridSearchResponse(
            original_query=original_query,
            mode=request.mode,
            top_k=request.top_k,
            rrf_k=request.rrf_k,
            lexical_weight=lex_w,
            semantic_weight=sem_w,
            total_candidates=len(fused),
            results=tuple(items),
            bm25_time_ms=bm25_ms,
            semantic_time_ms=sem_ms,
            fusion_time_ms=fusion_ms,
            execution_time_ms=total_ms,
            semantic_embedding_time_ms=sem_res.query_embedding_time_ms,
            semantic_normalization_time_ms=sem_res.normalization_time_ms,
            semantic_faiss_time_ms=sem_res.vector_search_time_ms,
            semantic_model_initialization_time_ms=sem_res.model_initialization_time_ms,
        )

    @staticmethod
    def _to_hybrid_item(
        candidate: FusedCandidate,
        lexical_weight: float,
        semantic_weight: float,
        original_query: str,
    ) -> HybridSearchItem:
        contributions = (
            RetrievalContribution(
                method="bm25",
                rank=candidate.bm25_rank,
                raw_score=candidate.bm25_score,
                rrf_score=candidate.bm25_rrf,
                weight=lexical_weight,
                weighted_contribution=candidate.bm25_contribution,
            ),
            RetrievalContribution(
                method="semantic",
                rank=candidate.semantic_rank,
                raw_score=candidate.semantic_similarity,
                rrf_score=candidate.semantic_rrf,
                weight=semantic_weight,
                weighted_contribution=candidate.semantic_contribution,
            ),
        )
        return HybridSearchItem(
            doc_id=candidate.doc_id,
            category=candidate.category,
            final_score=candidate.final_score,
            final_rank=candidate.final_rank,
            bm25_rank=candidate.bm25_rank,
            bm25_score=candidate.bm25_score,
            semantic_rank=candidate.semantic_rank,
            semantic_similarity=candidate.semantic_similarity,
            retrieved_by=candidate.retrieved_by,
            contributions=contributions,
            original_query=original_query,
        )

    @staticmethod
    def format_response(response: HybridSearchResponse) -> str:
        """Render a ``HybridSearchResponse`` as explainable text."""
        return format_hybrid_response(response)
