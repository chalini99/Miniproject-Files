"""Phase 6 benchmark: separate cold index-loading investigation vs warm query execution.

Investigates:
    1. File read and JSON deserialization time (``read_text`` + ``json.loads``)
    2. Cold ``load_index`` execution time without ``tracemalloc``
    3. Cold ``load_index`` execution time and memory footprint WITH ``tracemalloc``
       (to quantify the Phase 5 ~29.77s measurement vs uninstrumented loading)
    4. ``UnifiedSearchService`` initialization time
    5. Warm query latency across ``none``, ``tfidf``, and ``bm25`` (``OR`` and ``AND``)

Note:
    Benchmark timings depend on hardware, CPU clock, OS caching, Python runtime,
    and query posting-list sizes.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing import load_index
from src.search import (
    SearchMode,
    SearchRequest,
    UnifiedRankingMethod,
    UnifiedSearchService,
)

REPRESENTATIVE_QUERIES: tuple[str, ...] = (
    "space orbit",
    "computer graphics",
    "machine learning",
    "hockey game",
    "windows file system",
)


def run_benchmarks() -> None:
    """Measure cold index loading separately from warm unified search execution."""
    index_path = PROJECT_ROOT / "dataset" / "processed" / "inverted_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Saved inverted index not found at {index_path}. Run Phase 3 build_index.py first."
        )

    index_size_bytes = index_path.stat().st_size

    # 1. File read and JSON parse only
    t0 = time.perf_counter()
    raw_text = index_path.read_text(encoding="utf-8")
    read_elapsed = time.perf_counter() - t0

    t0 = time.perf_counter()
    _parsed = json.loads(raw_text)
    json_parse_elapsed = time.perf_counter() - t0
    del raw_text, _parsed

    # 2. Cold load_index WITHOUT tracemalloc
    t0 = time.perf_counter()
    index = load_index(index_path)
    cold_load_no_tracemalloc = time.perf_counter() - t0

    # 3. Cold load_index WITH tracemalloc (to measure memory & instrumentation overhead)
    tracemalloc.start()
    t0 = time.perf_counter()
    _traced_index = load_index(index_path)
    cold_load_with_tracemalloc = time.perf_counter() - t0
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del _traced_index

    # 4. UnifiedSearchService initialization
    t0 = time.perf_counter()
    service = UnifiedSearchService(index=index)
    service_init_elapsed = time.perf_counter() - t0

    print("=== MINISEARCH AI — Phase 6 Performance Investigation ===")
    print(f"Index artifact             : {index_path}")
    print(
        f"Index file size            : {index_size_bytes:,} bytes "
        f"({index_size_bytes / (1024 * 1024):.2f} MiB)"
    )
    print(
        f"Corpus size                : {index.get_document_count()} docs, "
        f"{index.get_term_count()} terms"
    )
    print("\n1. Cold Index Loading Breakdown (separated from query execution):")
    print(f"   - File read (UTF-8)                : {read_elapsed:.4f} s")
    print(f"   - JSON parse (json.loads)          : {json_parse_elapsed:.4f} s")
    print(
        "   - HashMap/Index reconstruction     : "
        f"{max(0.0, cold_load_no_tracemalloc - read_elapsed - json_parse_elapsed):.4f} s"
    )
    print(f"   - Total cold load (no tracemalloc) : {cold_load_no_tracemalloc:.4f} s")
    print(
        f"   - Cold load WITH tracemalloc       : {cold_load_with_tracemalloc:.4f} s "
        f"(x{cold_load_with_tracemalloc / max(1e-6, cold_load_no_tracemalloc):.2f} overhead)"
    )
    print(
        f"   - Traced memory during load        : current={current_mem / (1024 * 1024):.2f} MiB, "
        f"peak={peak_mem / (1024 * 1024):.2f} MiB"
    )
    print(f"   - UnifiedSearchService init        : {service_init_elapsed * 1000:.3f} ms")

    # 5. Warm query execution across ranking methods and modes
    print("\n2. Warm Query Execution Time (index kept in memory):")
    totals_ms: dict[tuple[str, str], float] = {
        ("none", "OR"): 0.0,
        ("tfidf", "OR"): 0.0,
        ("bm25", "OR"): 0.0,
        ("bm25", "AND"): 0.0,
    }

    for query in REPRESENTATIVE_QUERIES:
        print(f"\n  Query: {query!r}")
        for ranking, mode in (
            (UnifiedRankingMethod.NONE, SearchMode.OR),
            (UnifiedRankingMethod.TFIDF, SearchMode.OR),
            (UnifiedRankingMethod.BM25, SearchMode.OR),
            (UnifiedRankingMethod.BM25, SearchMode.AND),
        ):
            response = service.search(
                SearchRequest(query=query, mode=mode, ranking=ranking, limit=5)
            )
            totals_ms[(ranking.value, mode.value)] += response.execution_time_ms
            top_id = response.results[0].doc_id if response.results else "none"
            print(
                f"    - ranking={ranking.value:<5s} mode={mode.value:<3s} : "
                f"{response.execution_time_ms:6.3f} ms "
                f"(matches={response.total_matches}, top={top_id})"
            )

    n_queries = len(REPRESENTATIVE_QUERIES)
    print(f"\n3. Warm vs Cold Amortization ({n_queries} queries):")
    for (ranking_name, mode_name), total_ms in totals_ms.items():
        print(
            f"   - {ranking_name:<5s} ({mode_name:<3s}): total={total_ms:.3f} ms, "
            f"avg={total_ms / n_queries:.3f} ms/query"
        )
    print(
        f"   - Single cold load + {n_queries} warm BM25(OR) queries: "
        f"{cold_load_no_tracemalloc + (totals_ms[('bm25', 'OR')] / 1000.0):.4f} s"
    )
    print(
        f"   - Repeated cold load per query ({n_queries}x, uncached): "
        f"~{cold_load_no_tracemalloc * n_queries:.4f} s"
    )
    print(
        "\nNote: Measurements depend on hardware, OS filesystem cache, Python version, "
        "and posting-list lengths."
    )


if __name__ == "__main__":
    run_benchmarks()
