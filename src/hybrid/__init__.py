"""Hybrid Search and Reciprocal Rank Fusion package for MINISEARCH AI."""

from src.hybrid.evaluation import (
    EvaluationSummary,
    QueryEvaluationResult,
    RelevanceJudgment,
    evaluate_retrieval,
    mean_reciprocal_rank,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.hybrid.fusion import (
    FusedCandidate,
    RankedCandidate,
    reciprocal_rank_fusion,
    validate_fusion_weights,
    validate_rrf_k,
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
from src.hybrid.hybrid_search import (
    HybridSearchService,
    LexicalRankingRetriever,
    SemanticRetriever,
)

__all__ = [
    "EvaluationSummary",
    "FusedCandidate",
    "HybridMode",
    "HybridSearchItem",
    "HybridSearchRequest",
    "HybridSearchResponse",
    "HybridSearchService",
    "LexicalRankingRetriever",
    "QueryEvaluationResult",
    "RankedCandidate",
    "RelevanceJudgment",
    "RetrievalContribution",
    "SemanticRetriever",
    "evaluate_retrieval",
    "format_hybrid_response",
    "mean_reciprocal_rank",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "reciprocal_rank_fusion",
    "validate_fusion_weights",
    "validate_rrf_k",
    "weighted_reciprocal_rank_fusion",
]
