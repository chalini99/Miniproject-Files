"""From-scratch Okapi BM25 relevance scoring using the custom InvertedIndex.

Formulas:
    - BM25 IDF (non-negative Robertson-Sparck Jones variant):
      ``IDF(t) = log(1 + (N - DF(t) + 0.5) / (DF(t) + 0.5))``
      Returns ``0.0`` when ``N == 0``.
    - BM25 Document-Query Score:
      ``BM25(d, q) = sum(IDF(t) * [f(t, d) * (k1 + 1)] / [f(t, d) + k1 * (1 - b + b * |d| / avgdl)])``
      over unique processed query terms ``t``.

Default parameters:
    - ``k1 = 1.5``: Controls term-frequency saturation (higher ``k1`` slows saturation;
      ``k1 = 0`` ignores term frequency beyond presence).
    - ``b = 0.75``: Controls document-length normalization in ``[0, 1]`` (``b = 0``
      disables length normalization; ``b = 1`` applies full proportional normalization).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.indexing import HashMap, InvertedIndex
from src.ranking.ranking_models import TermContribution

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


def compute_bm25_idf(document_frequency: int, total_documents: int) -> float:
    """Compute BM25 IDF ``log(1 + (N - DF(t) + 0.5) / (DF(t) + 0.5))``."""
    if document_frequency < 0:
        raise ValueError("document_frequency must be non-negative.")
    if total_documents < 0:
        raise ValueError("total_documents must be non-negative.")
    if total_documents == 0:
        return 0.0
    return math.log(
        1.0 + (total_documents - document_frequency + 0.5) / (document_frequency + 0.5)
    )


def compute_bm25_term_score(
    term_frequency: int,
    document_length: int,
    avg_document_length: float,
    idf: float,
    *,
    k1: float = DEFAULT_K1,
    b: float = DEFAULT_B,
) -> float:
    """Compute BM25 relevance contribution for a single term in a document."""
    if term_frequency < 0:
        raise ValueError("term_frequency must be non-negative.")
    if document_length < 0:
        raise ValueError("document_length must be non-negative.")
    if avg_document_length < 0.0:
        raise ValueError("avg_document_length must be non-negative.")

    if term_frequency == 0 or document_length == 0 or avg_document_length == 0.0:
        return 0.0

    length_norm = 1.0 - b + b * (document_length / avg_document_length)
    denominator = term_frequency + k1 * length_norm
    if denominator == 0.0:
        return 0.0
    return idf * (term_frequency * (k1 + 1.0)) / denominator


class BM25Scorer:
    """Pure-Python BM25 scorer backed by InvertedIndex postings."""

    def __init__(
        self,
        index: InvertedIndex,
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        if not isinstance(k1, (int, float)) or isinstance(k1, bool):
            raise TypeError("k1 must be a numeric value.")
        if not isinstance(b, (int, float)) or isinstance(b, bool):
            raise TypeError("b must be a numeric value.")
        if not math.isfinite(k1) or k1 < 0.0:
            raise ValueError("k1 must be a finite number >= 0.0.")
        if not math.isfinite(b) or not (0.0 <= b <= 1.0):
            raise ValueError("b must be a finite number in [0.0, 1.0].")

        self._index = index
        self._k1 = float(k1)
        self._b = float(b)
        self._avgdl = self._compute_avgdl()

    def _compute_avgdl(self) -> float:
        total_docs = self._index.get_document_count()
        if total_docs == 0:
            return 0.0
        total_tokens = sum(doc.length for doc in self._index.get_all_documents())
        return total_tokens / total_docs

    @property
    def k1(self) -> float:
        """Return configured term-frequency saturation parameter k1."""
        return self._k1

    @property
    def b(self) -> float:
        """Return configured length-normalization parameter b."""
        return self._b

    @property
    def avgdl(self) -> float:
        """Return average indexed document length in tokens."""
        return self._avgdl

    def idf(self, term: str) -> float:
        """Compute BM25 IDF for ``term``."""
        total_docs = self._index.get_document_count()
        if total_docs == 0:
            return 0.0
        df = self._index.get_document_frequency(term)
        return compute_bm25_idf(df, total_docs)

    def score_document(
        self,
        doc_id: str,
        query_terms: Sequence[str],
    ) -> tuple[float, tuple[TermContribution, ...]]:
        """Score one document against unique ``query_terms`` using BM25."""
        total_docs = self._index.get_document_count()
        record = self._index.get_document_record(doc_id)
        if (
            total_docs == 0
            or self._avgdl == 0.0
            or record is None
            or record.length == 0
            or not query_terms
        ):
            return 0.0, ()

        total_score = 0.0
        contributions: list[TermContribution] = []
        seen: set[str] = set()

        for term in query_terms:
            if not term or term in seen:
                continue
            seen.add(term)

            df = self._index.get_document_frequency(term)
            if df == 0:
                continue

            freq = self._index.get_term_frequency(term, doc_id)
            if freq == 0:
                continue

            idf_val = compute_bm25_idf(df, total_docs)
            term_score = compute_bm25_term_score(
                term_frequency=freq,
                document_length=record.length,
                avg_document_length=self._avgdl,
                idf=idf_val,
                k1=self._k1,
                b=self._b,
            )

            total_score += term_score
            contributions.append(
                TermContribution(
                    term=term,
                    term_frequency=freq,
                    idf=idf_val,
                    score=term_score,
                )
            )

        return total_score, tuple(contributions)

    def score_query(
        self,
        query_terms: Sequence[str],
        candidate_doc_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float, tuple[TermContribution, ...]]]:
        """Score matching documents via inverted-index postings without full scan."""
        total_docs = self._index.get_document_count()
        if total_docs == 0 or self._avgdl == 0.0 or not query_terms:
            return []

        unique_terms: list[str] = []
        seen_terms: set[str] = set()
        for term in query_terms:
            if term and term not in seen_terms:
                seen_terms.add(term)
                unique_terms.append(term)

        if not unique_terms:
            return []

        allowed_docs = None if candidate_doc_ids is None else set(candidate_doc_ids)
        score_map: HashMap[float] = HashMap[float](initial_capacity=64)
        contrib_map: HashMap[list[TermContribution]] = HashMap[list[TermContribution]](
            initial_capacity=64
        )

        for term in unique_terms:
            df = self._index.get_document_frequency(term)
            if df == 0:
                continue
            idf_val = compute_bm25_idf(df, total_docs)

            for posting in self._index.get_postings(term):
                doc_id = posting.doc_id
                if allowed_docs is not None and doc_id not in allowed_docs:
                    continue

                record = self._index.get_document_record(doc_id)
                if record is None or record.length == 0:
                    continue

                term_score = compute_bm25_term_score(
                    term_frequency=posting.term_frequency,
                    document_length=record.length,
                    avg_document_length=self._avgdl,
                    idf=idf_val,
                    k1=self._k1,
                    b=self._b,
                )

                prev_score = score_map.get(doc_id, 0.0)
                score_map.put(doc_id, (0.0 if prev_score is None else prev_score) + term_score)

                contribs = contrib_map.get(doc_id)
                entry = TermContribution(
                    term=term,
                    term_frequency=posting.term_frequency,
                    idf=idf_val,
                    score=term_score,
                )
                if contribs is None:
                    contrib_map.put(doc_id, [entry])
                else:
                    contribs.append(entry)

        scored = [
            (
                doc_id,
                score,
                tuple(contrib_map.get(doc_id, []) or ()),
            )
            for doc_id, score in score_map.items()
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored
