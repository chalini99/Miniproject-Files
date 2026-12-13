"""Unit tests for src.ranking.tfidf."""

import math

import pytest

from src.indexing import InvertedIndex
from src.ranking.tfidf import TFIDFScorer, compute_idf, compute_tf


def _sample_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document("doc_1", ["python", "python", "search"], category="tech")
    index.add_document("doc_2", ["python", "index", "ranking", "bm25"], category="ir")
    index.add_document("doc_3", ["space", "orbit"], category="sci")
    return index


def test_normalized_tf_and_smoothed_idf() -> None:
    assert compute_tf(2, 4) == pytest.approx(0.5)
    assert compute_tf(0, 4) == 0.0
    assert compute_tf(0, 0) == 0.0

    # N=3, DF=2 -> log((3 + 1) / (2 + 1)) + 1 = log(4/3) + 1
    expected_idf = math.log(4.0 / 3.0) + 1.0
    assert compute_idf(2, 3) == pytest.approx(expected_idf)
    assert compute_idf(0, 0) == 0.0


def test_tfidf_score_matches_hand_calculation() -> None:
    index = _sample_index()
    scorer = TFIDFScorer(index)

    # Query "python": N=3, DF=2, IDF = log(4/3) + 1
    idf_python = math.log(4.0 / 3.0) + 1.0
    # doc_1 has tf = 2/3; TF-IDF(t,d) = (2/3)*idf; Score = ((2/3)*idf) * idf
    expected_doc1 = (2.0 / 3.0) * idf_python * idf_python
    expected_doc2 = (1.0 / 4.0) * idf_python * idf_python

    score1, contribs1 = scorer.score_document("doc_1", ["python"])
    score2, _ = scorer.score_document("doc_2", ["python"])
    score3, contribs3 = scorer.score_document("doc_3", ["python"])

    assert score1 == pytest.approx(expected_doc1)
    assert score2 == pytest.approx(expected_doc2)
    assert score3 == 0.0
    assert len(contribs1) == 1
    assert contribs1[0].term == "python"
    assert contribs1[0].term_frequency == 2
    assert contribs3 == ()


def test_tfidf_multi_term_query_scoring() -> None:
    index = _sample_index()
    scorer = TFIDFScorer(index)

    idf_python = math.log(4.0 / 3.0) + 1.0
    idf_search = math.log(4.0 / 2.0) + 1.0
    expected_doc1 = ((2.0 / 3.0) * idf_python * idf_python) + (
        (1.0 / 3.0) * idf_search * idf_search
    )
    expected_doc2 = (1.0 / 4.0) * idf_python * idf_python

    results = scorer.score_query(["python", "search"])
    assert [doc_id for doc_id, _, _ in results] == ["doc_1", "doc_2"]
    assert results[0][1] == pytest.approx(expected_doc1)
    assert results[1][1] == pytest.approx(expected_doc2)


def test_tfidf_unknown_empty_and_zero_doc_index() -> None:
    index = _sample_index()
    scorer = TFIDFScorer(index)

    assert scorer.score_query(["nonexistent"]) == []
    assert scorer.score_query([]) == []
    assert scorer.score_document("doc_1", ["nonexistent"]) == (0.0, ())

    empty_index = InvertedIndex()
    empty_scorer = TFIDFScorer(empty_index)
    assert empty_scorer.idf("python") == 0.0
    assert empty_scorer.score_query(["python"]) == []


def test_tfidf_deterministic_results() -> None:
    scorer = TFIDFScorer(_sample_index())
    first = scorer.score_query(["python", "search"])
    second = scorer.score_query(["python", "search"])
    assert first == second
