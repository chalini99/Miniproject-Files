"""Unit tests for src.ranking.bm25."""

import math

import pytest

from src.indexing import InvertedIndex
from src.ranking.bm25 import BM25Scorer, compute_bm25_idf


def _sample_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document("doc_short", ["python", "python", "search"], category="tech")  # len=3
    index.add_document(
        "doc_long",
        ["python", "index", "search", "bm25", "ranking", "system"],
        category="ir",
    )  # len=6
    return index


def test_bm25_idf_and_score_calculation() -> None:
    index = _sample_index()
    scorer = BM25Scorer(index, k1=1.5, b=0.75)

    assert scorer.avgdl == pytest.approx(4.5)
    # N=2, DF=2 -> log(1 + (2 - 2 + 0.5) / (2 + 0.5)) = log(1.2)
    expected_idf = math.log(1.0 + 0.5 / 2.5)
    assert compute_bm25_idf(2, 2) == pytest.approx(expected_idf)
    assert scorer.idf("python") == pytest.approx(expected_idf)

    # doc_short: |d|=3, f=2, norm=1-0.75+0.75*(3/4.5)=0.75
    expected_short = expected_idf * (2.0 * 2.5) / (2.0 + 1.5 * 0.75)
    # doc_long: |d|=6, f=1, norm=1-0.75+0.75*(6/4.5)=1.25
    expected_long = expected_idf * (1.0 * 2.5) / (1.0 + 1.5 * 1.25)

    score_short, contribs_short = scorer.score_document("doc_short", ["python"])
    score_long, _ = scorer.score_document("doc_long", ["python"])

    assert score_short == pytest.approx(expected_short)
    assert score_long == pytest.approx(expected_long)
    assert len(contribs_short) == 1
    assert contribs_short[0].term == "python"


def test_bm25_configurable_k1_and_b_and_length_normalization() -> None:
    index = InvertedIndex()
    index.add_document("short", ["alpha", "beta"])  # len=2
    index.add_document("long", ["alpha", "gamma", "delta", "epsilon", "zeta", "eta"])  # len=6

    # With b=0.0 (no length normalization), equal TF=1 yields identical scores
    scorer_no_len = BM25Scorer(index, k1=1.5, b=0.0)
    s_short_b0, _ = scorer_no_len.score_document("short", ["alpha"])
    s_long_b0, _ = scorer_no_len.score_document("long", ["alpha"])
    assert s_short_b0 == pytest.approx(s_long_b0)

    # With b=1.0 (full length normalization), shorter doc scores strictly higher
    scorer_full_len = BM25Scorer(index, k1=1.5, b=1.0)
    s_short_b1, _ = scorer_full_len.score_document("short", ["alpha"])
    s_long_b1, _ = scorer_full_len.score_document("long", ["alpha"])
    assert s_short_b1 > s_long_b1

    # With k1=0.0, term frequency beyond presence does not increase score
    index_tf = InvertedIndex()
    index_tf.add_document("d1", ["alpha", "beta"])
    index_tf.add_document("d2", ["alpha", "alpha"])
    scorer_k0 = BM25Scorer(index_tf, k1=0.0, b=0.75)
    s1, _ = scorer_k0.score_document("d1", ["alpha"])
    s2, _ = scorer_k0.score_document("d2", ["alpha"])
    assert s1 == pytest.approx(s2)


def test_bm25_invalid_parameters() -> None:
    index = _sample_index()
    with pytest.raises(ValueError, match="k1"):
        BM25Scorer(index, k1=-0.1)
    with pytest.raises(ValueError, match="b"):
        BM25Scorer(index, b=-0.1)
    with pytest.raises(ValueError, match="b"):
        BM25Scorer(index, b=1.5)
    with pytest.raises(TypeError):
        BM25Scorer(index, k1=True)  # type: ignore[arg-type]


def test_bm25_unknown_empty_and_zero_avgdl() -> None:
    scorer = BM25Scorer(_sample_index())
    assert scorer.score_query(["unknown"]) == []
    assert scorer.score_query([]) == []

    # Corpus with only empty documents (avgdl == 0.0)
    zero_len_index = InvertedIndex()
    zero_len_index.add_document("empty_1", [])
    zero_len_index.add_document("empty_2", [])
    zero_scorer = BM25Scorer(zero_len_index)
    assert zero_scorer.avgdl == 0.0
    assert zero_scorer.score_document("empty_1", ["python"]) == (0.0, ())
    assert zero_scorer.score_query(["python"]) == []
