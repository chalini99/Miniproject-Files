"""Phase 8 benchmarks comparing BM25, Semantic FAISS, Standard RRF, and Weighted RRF.

Separates cold artifact/model loading time from warm per-query latency and does
not use tracemalloc instrumentation during primary latency measurements.
"""

from __future__ import annotations

import ctypes
import platform
import sys
import time
from ctypes import wintypes
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid import HybridMode, HybridSearchRequest, HybridSearchService
from src.indexing import load_index
from src.ranking import RankingEngine
from src.semantic import SemanticSearchService

REPRESENTATIVE_QUERIES: tuple[str, ...] = (
    "space orbit",
    "orbital spacecraft propulsion mission",
    "computer graphics 3d rendering",
    "hockey playoff game score",
    "encryption privacy public key",
    "windows operating system file error",
)

TOP_K = 10
RRF_K = 60
LEXICAL_WEIGHT = 0.6
SEMANTIC_WEIGHT = 0.4


def _get_process_rss_mib() -> float | None:
    """Return process WorkingSetSize in MiB on Windows, or None."""
    if sys.platform != "win32":
        return None

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    get_current_process = ctypes.windll.kernel32.GetCurrentProcess
    get_current_process.restype = wintypes.HANDLE
    get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_process_memory_info.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    get_process_memory_info.restype = wintypes.BOOL
    handle = get_current_process()
    if get_process_memory_info(handle, ctypes.byref(counters), counters.cb):
        return counters.WorkingSetSize / (1024 * 1024)
    return None


def run_benchmarks() -> None:
    """Benchmark BM25, Semantic, Standard RRF, and Weighted RRF separately from load."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    inv_path = processed_dir / "inverted_index.json"
    faiss_path = processed_dir / "faiss_index.faiss"
    faiss_meta_path = processed_dir / "faiss_metadata.json"

    rss_start = _get_process_rss_mib()

    t0 = time.perf_counter()
    inverted_index = load_index(inv_path)
    inv_load_s = time.perf_counter() - t0
    ranking_engine = RankingEngine(index=inverted_index)

    t0 = time.perf_counter()
    semantic_service = SemanticSearchService.from_artifacts(faiss_path, faiss_meta_path)
    sem_load_s = time.perf_counter() - t0

    hybrid_service = HybridSearchService(
        lexical_engine=ranking_engine,
        semantic_service=semantic_service,
    )

    # Warm up PyTorch/FAISS/HashMap code paths before timing warm queries
    _ = hybrid_service.search(
        HybridSearchRequest(query="warmup query", mode=HybridMode.HYBRID, top_k=TOP_K, rrf_k=RRF_K)
    )

    rss_ready = _get_process_rss_mib()

    print("=== MINISEARCH AI — Phase 8 Hybrid Search Benchmarks ===")
    print(f"Python / OS        : {platform.python_version()} | {platform.platform()}")
    print(
        f"Dataset size       : {inverted_index.get_document_count()} docs "
        f"({inverted_index.get_term_count()} lexical terms, "
        f"{semantic_service.vector_index.size} FAISS vectors)"
    )
    print(f"Semantic model     : {semantic_service.model.model_name}")
    print(
        f"Config             : queries={len(REPRESENTATIVE_QUERIES)}, top_k={TOP_K}, "
        f"rrf_k={RRF_K}, weighted=({LEXICAL_WEIGHT}, {SEMANTIC_WEIGHT})"
    )
    print(
        f"Cold load time     : inverted_index={inv_load_s:.4f} s, "
        f"semantic_model+faiss={sem_load_s:.4f} s"
    )

    modes = (
        HybridMode.BM25,
        HybridMode.SEMANTIC,
        HybridMode.HYBRID,
        HybridMode.WEIGHTED_HYBRID,
    )
    totals: dict[HybridMode, dict[str, float]] = {
        mode: {"bm25": 0.0, "semantic": 0.0, "fusion": 0.0, "total": 0.0}
        for mode in modes
    }

    print("\nPer-Query Warm Latency (ms):")
    for query in REPRESENTATIVE_QUERIES:
        print(f"\n  Query: {query!r}")
        for mode in modes:
            req = HybridSearchRequest(
                query=query,
                mode=mode,
                top_k=TOP_K,
                rrf_k=RRF_K,
                lexical_weight=LEXICAL_WEIGHT,
                semantic_weight=SEMANTIC_WEIGHT,
            )
            resp = hybrid_service.search(req)
            totals[mode]["bm25"] += resp.bm25_time_ms
            totals[mode]["semantic"] += resp.semantic_time_ms
            totals[mode]["fusion"] += resp.fusion_time_ms
            totals[mode]["total"] += resp.execution_time_ms

            top_doc = resp.results[0].doc_id if resp.results else "none"
            top_score = f"{resp.results[0].final_score:.6f}" if resp.results else "0.0"
            print(
                f"    - {mode.value:<15s}: total={resp.execution_time_ms:6.2f} ms "
                f"(bm25={resp.bm25_time_ms:5.2f}, sem={resp.semantic_time_ms:5.2f}, "
                f"fuse={resp.fusion_time_ms:5.3f}) | top={top_doc} ({top_score})"
            )

    n = len(REPRESENTATIVE_QUERIES)
    print(f"\nAverage Warm Latency Summary ({n} queries):")
    for mode in modes:
        m = totals[mode]
        print(
            f"  - {mode.value:<15s}: avg_total={m['total'] / n:6.2f} ms "
            f"(bm25={m['bm25'] / n:5.2f} ms, semantic={m['semantic'] / n:5.2f} ms, "
            f"fusion={m['fusion'] / n:5.3f} ms)"
        )

    rss_end = _get_process_rss_mib()
    if rss_start is not None and rss_ready is not None and rss_end is not None:
        print(
            f"\nProcess Working Set (RSS): baseline={rss_start:.1f} MiB, "
            f"after_load={rss_ready:.1f} MiB, after_queries={rss_end:.1f} MiB"
        )
    print(
        "\nNote: Latency depends on CPU hardware, OS caching, Python/PyTorch runtime, "
        "and candidate pool sizes. Latency measurements do not measure retrieval accuracy."
    )


if __name__ == "__main__":
    run_benchmarks()
