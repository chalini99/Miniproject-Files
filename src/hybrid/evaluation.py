"""Retrieval quality evaluation metrics for relevance-judged query datasets."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RelevanceJudgment:
    """Query-to-document relevance ground truth for offline IR evaluation."""

    query: str
    relevant_docs: Mapping[str, float]


@dataclass(frozen=True)
class QueryEvaluationResult:
    """Evaluation metrics for one judged query at cutoff ``k``."""

    query: str
    k: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated offline evaluation metrics across judged queries."""

    k: int
    num_queries: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    mrr: float
    mean_ndcg_at_k: float
    per_query: tuple[QueryEvaluationResult, ...]


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer >= 1.")
    return k


def precision_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | Mapping[str, float],
    k: int,
) -> float:
    """Compute Precision@K: fraction of top-K retrieved documents that are relevant."""
    cutoff = _validate_k(k)
    top_k = list(retrieved_ids[:cutoff])
    if not top_k:
        return 0.0

    rel_set = (
        {doc_id for doc_id, grade in relevant_ids.items() if grade > 0.0}
        if isinstance(relevant_ids, Mapping)
        else set(relevant_ids)
    )
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / len(top_k)


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | Mapping[str, float],
    k: int,
) -> float:
    """Compute Recall@K: fraction of relevant documents retrieved in top-K."""
    cutoff = _validate_k(k)
    rel_set = (
        {doc_id for doc_id, grade in relevant_ids.items() if grade > 0.0}
        if isinstance(relevant_ids, Mapping)
        else set(relevant_ids)
    )
    if not rel_set:
        return 0.0

    hits = sum(1 for doc_id in retrieved_ids[:cutoff] if doc_id in rel_set)
    return hits / len(rel_set)


def reciprocal_rank(
    retrieved_ids: Sequence[str],
    relevant_ids: set[str] | Mapping[str, float],
) -> float:
    """Compute Reciprocal Rank (1 / rank of first relevant document, or 0.0)."""
    rel_set = (
        {doc_id for doc_id, grade in relevant_ids.items() if grade > 0.0}
        if isinstance(relevant_ids, Mapping)
        else set(relevant_ids)
    )
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(
    judged_results: Sequence[tuple[Sequence[str], set[str] | Mapping[str, float]]],
) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a list of (retrieved, relevant) pairs."""
    if not judged_results:
        return 0.0
    total = sum(reciprocal_rank(ret, rel) for ret, rel in judged_results)
    return total / len(judged_results)


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    graded_relevance: Mapping[str, float],
    k: int,
) -> float:
    """Compute Normalized Discounted Cumulative Gain (nDCG@K)."""
    cutoff = _validate_k(k)
    if not graded_relevance:
        return 0.0

    dcg = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:cutoff], start=1):
        rel = max(0.0, float(graded_relevance.get(doc_id, 0.0)))
        if rel > 0.0:
            dcg += (2.0**rel - 1.0) / math.log2(rank + 1)

    ideal_rels = sorted(
        (max(0.0, float(rel)) for rel in graded_relevance.values() if rel > 0.0),
        reverse=True,
    )[:cutoff]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_rels, start=1)
    )
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_retrieval(
    queries_and_retrieved: Sequence[tuple[RelevanceJudgment, Sequence[str]]],
    *,
    k: int = 10,
) -> EvaluationSummary:
    """Evaluate retrieved document lists against explicit relevance judgments."""
    cutoff = _validate_k(k)
    if not queries_and_retrieved:
        return EvaluationSummary(
            k=cutoff,
            num_queries=0,
            mean_precision_at_k=0.0,
            mean_recall_at_k=0.0,
            mrr=0.0,
            mean_ndcg_at_k=0.0,
            per_query=(),
        )

    per_query: list[QueryEvaluationResult] = []
    for judgment, retrieved in queries_and_retrieved:
        p_k = precision_at_k(retrieved, judgment.relevant_docs, cutoff)
        r_k = recall_at_k(retrieved, judgment.relevant_docs, cutoff)
        rr = reciprocal_rank(retrieved, judgment.relevant_docs)
        ndcg_k = ndcg_at_k(retrieved, judgment.relevant_docs, cutoff)
        per_query.append(
            QueryEvaluationResult(
                query=judgment.query,
                k=cutoff,
                precision_at_k=p_k,
                recall_at_k=r_k,
                reciprocal_rank=rr,
                ndcg_at_k=ndcg_k,
            )
        )

    n = len(per_query)
    return EvaluationSummary(
        k=cutoff,
        num_queries=n,
        mean_precision_at_k=sum(q.precision_at_k for q in per_query) / n,
        mean_recall_at_k=sum(q.recall_at_k for q in per_query) / n,
        mrr=sum(q.reciprocal_rank for q in per_query) / n,
        mean_ndcg_at_k=sum(q.ndcg_at_k for q in per_query) / n,
        per_query=tuple(per_query),
    )
