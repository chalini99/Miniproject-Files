"""Phase 5 benchmarks for TF-IDF and BM25 ranking over the 1,000-document corpus.

Measures using ``time.perf_counter()``:
    1. Index load time and file size on disk
    2. TF-IDF and BM25 scorer initialization overhead
    3. Direct TF-IDF vs BM25 query scoring time
    4. Full RankingEngine search execution time (preprocessing + retrieval + scoring + sort)
    5. Batch multi-query execution across representative queries

Note:
    Timings depend on hardware, CPU frequency, OS caching, Python runtime,
    and query postings lengths.
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing import load_index
from src.ranking import BM25Scorer, RankingEngine, RankingMethod, TFIDFScorer
from src.search import QueryProcessor

REPRESENTATIVE_QUERIES: tuple[str, ...] = (
    "space orbit",
    "computer graphics",
    "machine learning",
    "hockey game",
    "windows file system",
)


def run_benchmarks() -> None:
    """Measure and report TF-IDF and BM25 performance on the 1,000-document index."""
    index_path = PROJECT_ROOT / "dataset" / "processed" / "inverted_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Saved inverted index not found at {index_path}. Run Phase 3 build_index.py first."
        )

    index_size_bytes = index_path.stat().st_size

    tracemalloc.start()
    load_start = time.perf_counter()
    index = load_index(index_path)
    load_elapsed = time.perf_counter() - load_start
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    processor = QueryProcessor()

    tfidf_init_start = time.perf_counter()
    tfidf_scorer = TFIDFScorer(index)
    tfidf_init_elapsed = time.perf_counter() - tfidf_init_start

    bm25_init_start = time.perf_counter()
    bm25_scorer = BM25Scorer(index)
    bm25_init_elapsed = time.perf_counter() - bm25_init_start

    engine = RankingEngine(index=index, query_processor=processor)

    print("=== MINISEARCH AI — Phase 5 Ranking Benchmarks ===")
    print(f"Index file          : {index_path}")
    print(
        f"Index storage size  : {index_size_bytes:,} bytes "
        f"({index_size_bytes / (1024 * 1024):.2f} MiB)"
    )
    print(f"Documents / Terms   : {index.get_document_count()} / {index.get_term_count()}")
    print(f"BM25 avgdl          : {bm25_scorer.avgdl:.2f} tokens")
    print(f"Index load time     : {load_elapsed:.6f} s")
    print(
        f"Loaded memory (tracemalloc): current={current_mem / (1024 * 1024):.2f} MiB, "
        f"peak={peak_mem / (1024 * 1024):.2f} MiB"
    )
    print(
        f"Scorer init time    : TF-IDF={tfidf_init_elapsed:.6f} s, "
        f"BM25={bm25_init_elapsed:.6f} s"
    )

    print("\nPer-Query Scorer & RankingEngine Measurements:")
    tfidf_scorer_total = 0.0
    bm25_scorer_total = 0.0
    tfidf_engine_total = 0.0
    bm25_engine_total = 0.0

    for query in REPRESENTATIVE_QUERIES:
        terms = processor.process(query).unique_terms

        t0 = time.perf_counter()
        tfidf_hits = tfidf_scorer.score_query(terms)
        t_tfidf_score = time.perf_counter() - t0
        tfidf_scorer_total += t_tfidf_score

        t0 = time.perf_counter()
        bm25_hits = bm25_scorer.score_query(terms)
        t_bm25_score = time.perf_counter() - t0
        bm25_scorer_total += t_bm25_score

        t0 = time.perf_counter()
        tfidf_res = engine.search(query, ranking=RankingMethod.TFIDF)
        t_tfidf_eng = time.perf_counter() - t0
        tfidf_engine_total += t_tfidf_eng

        t0 = time.perf_counter()
        bm25_res = engine.search(query, ranking=RankingMethod.BM25)
        t_bm25_eng = time.perf_counter() - t0
        bm25_engine_total += t_bm25_eng

        top_tfidf = tfidf_res.results[0].doc_id if tfidf_res.results else "none"
        top_bm25 = bm25_res.results[0].doc_id if bm25_res.results else "none"

        print(f"\n  Query: {query!r} (matches={len(tfidf_hits)})")
        print(
            f"    1. TF-IDF scoring       : {t_tfidf_score * 1000:.3f} ms "
            f"(top={top_tfidf})"
        )
        print(
            f"    2. BM25 scoring         : {t_bm25_score * 1000:.3f} ms "
            f"(hits={len(bm25_hits)}, top={top_bm25})"
        )
        print(f"    3. RankingEngine TF-IDF : {t_tfidf_eng * 1000:.3f} ms")
        print(f"    4. RankingEngine BM25   : {t_bm25_eng * 1000:.3f} ms")

    query_count = len(REPRESENTATIVE_QUERIES)
    print(f"\nBatch Execution Summary ({query_count} queries):")
    print(
        f"  TF-IDF scorer total : {tfidf_scorer_total * 1000:.3f} ms "
        f"(avg {(tfidf_scorer_total / query_count) * 1000:.3f} ms/query)"
    )
    print(
        f"  BM25 scorer total   : {bm25_scorer_total * 1000:.3f} ms "
        f"(avg {(bm25_scorer_total / query_count) * 1000:.3f} ms/query)"
    )
    print(
        f"  RankingEngine TF-IDF: {tfidf_engine_total * 1000:.3f} ms "
        f"(avg {(tfidf_engine_total / query_count) * 1000:.3f} ms/query)"
    )
    print(
        f"  RankingEngine BM25  : {bm25_engine_total * 1000:.3f} ms "
        f"(avg {(bm25_engine_total / query_count) * 1000:.3f} ms/query)"
    )
    print(
        "\nNote: Benchmark timings depend on hardware, CPU clock, OS filesystem "
        "caching, Python runtime, and query posting-list sizes."
    )


if __name__ == "__main__":
    run_benchmarks()
