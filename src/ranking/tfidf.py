"""From-scratch TF-IDF relevance scoring using the custom InvertedIndex.

Formulas:
    - Normalized Term Frequency:
      ``TF(t, d) = f(t, d) / max(1, |d|)`` (returns ``0.0`` when ``f(t, d) == 0``
      or ``|d| == 0``).
    - Smoothed Inverse Document Frequency:
      ``IDF(t) = log((N + 1) / (DF(t) + 1)) + 1`` using ``math.log``.
      Returns ``0.0`` when ``N == 0`` (empty index).
    - Document-term TF-IDF weight:
      ``TF-IDF(t, d) = TF(t, d) * IDF(t)``.
    - Multi-term query score (unique processed query terms ``q``):
      ``Score(d, q) = sum(TF-IDF(t, d) * IDF(t) for t in q)``,
      where each unique query term is weighted by ``IDF(t)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from src.indexing import HashMap, InvertedIndex
from src.ranking.ranking_models import TermContribution


def compute_tf(term_frequency: int, document_length: int) -> float:
    """Compute normalized term frequency ``f(t, d) / max(1, |d|)``."""
    if term_frequency < 0:
        raise ValueError("term_frequency must be non-negative.")
    if document_length < 0:
        raise ValueError("document_length must be non-negative.")
    if term_frequency == 0 or document_length == 0:
        return 0.0
    return term_frequency / max(1, document_length)


def compute_idf(document_frequency: int, total_documents: int) -> float:
    """Compute smoothed IDF ``log((N + 1) / (DF(t) + 1)) + 1``."""
    if document_frequency < 0:
        raise ValueError("document_frequency must be non-negative.")
    if total_documents < 0:
        raise ValueError("total_documents must be non-negative.")
    if total_documents == 0:
        return 0.0
    return math.log((total_documents + 1) / (document_frequency + 1)) + 1.0


class TFIDFScorer:
    """Pure-Python TF-IDF scorer backed by InvertedIndex postings."""

    def __init__(self, index: InvertedIndex) -> None:
        self._index = index

    def document_count(self) -> int:
        """Return total number of documents N in the index."""
        return self._index.get_document_count()

    def idf(self, term: str) -> float:
        """Compute smoothed IDF for ``term`` in the current index."""
        total_docs = self._index.get_document_count()
        if total_docs == 0:
            return 0.0
        df = self._index.get_document_frequency(term)
        return compute_idf(df, total_docs)

    def tf(self, term: str, doc_id: str) -> float:
        """Compute normalized TF for ``term`` inside ``doc_id``."""
        record = self._index.get_document_record(doc_id)
        if record is None or record.length == 0:
            return 0.0
        freq = self._index.get_term_frequency(term, doc_id)
        return compute_tf(freq, record.length)

    def term_weight(self, term: str, doc_id: str) -> float:
        """Compute document-term weight ``TF-IDF(t, d) = TF(t, d) * IDF(t)``."""
        tf_val = self.tf(term, doc_id)
        if tf_val == 0.0:
            return 0.0
        return tf_val * self.idf(term)

    def score_document(
        self,
        doc_id: str,
        query_terms: Sequence[str],
    ) -> tuple[float, tuple[TermContribution, ...]]:
        """Score one document against unique ``query_terms``.

        Returns ``(total_score, per_term_contributions)``.
        """
        total_docs = self._index.get_document_count()
        record = self._index.get_document_record(doc_id)
        if total_docs == 0 or record is None or record.length == 0 or not query_terms:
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

            tf_val = compute_tf(freq, record.length)
            idf_val = compute_idf(df, total_docs)
            tfidf_weight = tf_val * idf_val
            contribution = tfidf_weight * idf_val

            total_score += contribution
            contributions.append(
                TermContribution(
                    term=term,
                    term_frequency=freq,
                    idf=idf_val,
                    score=contribution,
                )
            )

        return total_score, tuple(contributions)

    def score_query(
        self,
        query_terms: Sequence[str],
        candidate_doc_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, float, tuple[TermContribution, ...]]]:
        """Score matching documents via inverted-index postings without full scan.

        Args:
            query_terms: Sequence of preprocessed query terms (deduplicated internally).
            candidate_doc_ids: Optional subset of doc IDs (e.g., from AND filter)
                to restrict scoring to.

        Returns:
            List of ``(doc_id, score, contributions)`` sorted by descending score,
            then ascending ``doc_id``.
        """
        total_docs = self._index.get_document_count()
        if total_docs == 0 or not query_terms:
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
            idf_val = compute_idf(df, total_docs)

            for posting in self._index.get_postings(term):
                doc_id = posting.doc_id
                if allowed_docs is not None and doc_id not in allowed_docs:
                    continue

                record = self._index.get_document_record(doc_id)
                if record is None or record.length == 0:
                    continue

                tf_val = compute_tf(posting.term_frequency, record.length)
                term_score = (tf_val * idf_val) * idf_val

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
