"""Phase 7 benchmarks for Hugging Face embeddings and FAISS semantic search.

Measures separately (without tracemalloc distorting primary latencies):
    1. Model loading time
    2. Document embedding generation time & throughput (docs/sec)
    3. Embedding artifact size on disk
    4. FAISS IndexFlatIP construction time & artifact size on disk
    5. Query embedding latency
    6. Vector search latency (FAISS)
    7. End-to-end semantic query latency
    8. Process memory usage (via Windows kernel32 WorkingSetSize, no tracemalloc overhead)

Note:
    Timings depend on CPU hardware, OS caching, Python/PyTorch runtime, and batch size.
"""

from __future__ import annotations

import ctypes
import platform
import sys
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddingModelConfig,
    HuggingFaceEmbeddingModel,
    generate_document_embeddings,
    load_embeddings,
    save_embeddings,
)
from src.semantic import SemanticSearchService
from src.vector_store import FaissVectorIndex, save_vector_index

REPRESENTATIVE_QUERIES: tuple[str, ...] = (
    "orbital spacecraft propulsion mission",
    "computer graphics 3d rendering shader",
    "ice hockey playoff game score",
    "encryption cryptography public key privacy",
    "windows operating system file error",
)


def _get_process_rss_mib() -> float | None:
    """Return current process working set (RSS) in MiB on Windows, or None."""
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
    """Run Phase 7 semantic search benchmarks against the 1,000-document corpus."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    jsonl_path = processed_dir / "processed_documents.jsonl"
    emb_path = processed_dir / "embeddings.npy"
    emb_meta_path = processed_dir / "embedding_metadata.json"
    faiss_path = processed_dir / "faiss_index.faiss"
    faiss_meta_path = processed_dir / "faiss_metadata.json"

    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Processed JSONL corpus not found at {jsonl_path}")

    print("=== MINISEARCH AI — Phase 7 Semantic Search Benchmarks ===")
    print(
        f"Hardware / OS       : {platform.platform()} | "
        f"{platform.machine()} | Python {platform.python_version()}"
    )
    rss_before = _get_process_rss_mib()

    # 1. Model loading time
    t0 = time.perf_counter()
    model = HuggingFaceEmbeddingModel(
        EmbeddingModelConfig(model_name=DEFAULT_MODEL_NAME, device="cpu", batch_size=32)
    )
    model.load()
    model_load_s = time.perf_counter() - t0
    rss_after_model = _get_process_rss_mib()

    print(f"Model               : {model.model_name} (rev={model.model_revision}, dim={model.embedding_dimension})")
    print(f"1. Model load time  : {model_load_s:.4f} s")

    # 2 & 3. Document embedding generation & artifact size
    # If persisted artifacts already exist, measure fresh encoding in memory without
    # modifying persisted artifacts, and also report persisted artifact sizes.
    if emb_path.is_file() and emb_meta_path.is_file():
        corpus = load_embeddings(emb_path, emb_meta_path, expected_model_name=DEFAULT_MODEL_NAME)
        # Benchmark actual batch encoding latency on all 1,000 docs without overwriting disk
        fresh_corpus = generate_document_embeddings(jsonl_path, model, batch_size=32)
        gen_time_s = fresh_corpus.generation_time_seconds
        emb_file_bytes = emb_path.stat().st_size
        emb_meta_bytes = emb_meta_path.stat().st_size
        corpus = fresh_corpus
    else:
        corpus = generate_document_embeddings(jsonl_path, model, batch_size=32)
        gen_time_s = corpus.generation_time_seconds
        with tempfile.TemporaryDirectory() as tmp_dir:
            emb_file_bytes, emb_meta_bytes = save_embeddings(
                corpus,
                Path(tmp_dir) / "embeddings.npy",
                Path(tmp_dir) / "embedding_metadata.json",
                force=True,
            )

    throughput = len(corpus.doc_ids) / max(1e-6, gen_time_s)
    print(f"2. Doc embedding gen: {gen_time_s:.4f} s ({len(corpus.doc_ids)} docs)")
    print(f"3. Throughput       : {throughput:.2f} docs/s")
    print(
        f"4. Embedding size   : {emb_file_bytes:,} bytes (.npy) + "
        f"{emb_meta_bytes:,} bytes (metadata)"
    )

    # 5 & 6. FAISS IndexFlatIP construction time & artifact size
    t0 = time.perf_counter()
    vector_index = FaissVectorIndex(dimension=corpus.embedding_dim)
    vector_index.add_embeddings(corpus.embeddings, corpus.doc_ids, corpus.categories)
    faiss_build_ms = (time.perf_counter() - t0) * 1000.0

    if faiss_path.is_file() and faiss_meta_path.is_file():
        faiss_bytes = faiss_path.stat().st_size
        faiss_meta_bytes = faiss_meta_path.stat().st_size
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            faiss_bytes, faiss_meta_bytes = save_vector_index(
                vector_index,
                Path(tmp_dir) / "faiss_index.faiss",
                Path(tmp_dir) / "faiss_metadata.json",
                model_name=corpus.model_name,
                model_revision=corpus.model_revision,
                force=True,
            )

    print(f"5. FAISS build time : {faiss_build_ms:.3f} ms (IndexFlatIP)")
    print(
        f"6. FAISS index size : {faiss_bytes:,} bytes (.faiss) + "
        f"{faiss_meta_bytes:,} bytes (metadata)"
    )

    # 7, 8, 9. Query embedding, vector search, and end-to-end semantic query latency
    service = SemanticSearchService(vector_index=vector_index, model=model)
    # Warm up one query so PyTorch CPU thread pools are initialized
    _ = service.search("warmup query", top_k=5)

    embed_ms_total = 0.0
    search_ms_total = 0.0
    e2e_ms_total = 0.0

    print("\n7-9. Warm Semantic Query Latency (top_k=5):")
    for query in REPRESENTATIVE_QUERIES:
        resp = service.search(query, top_k=5)
        embed_ms_total += resp.query_embedding_time_ms
        search_ms_total += resp.vector_search_time_ms
        e2e_ms_total += resp.execution_time_ms
        top_hit = resp.results[0]
        print(
            f"  Query: {query!r}\n"
            f"    embed={resp.query_embedding_time_ms:.2f} ms, "
            f"faiss_search={resp.vector_search_time_ms:.3f} ms, "
            f"total={resp.execution_time_ms:.2f} ms | "
            f"top={top_hit.doc_id} ({top_hit.category}, score={top_hit.score:.4f})"
        )

    n = len(REPRESENTATIVE_QUERIES)
    rss_final = _get_process_rss_mib()
    print(f"\nAverage over {n} queries:")
    print(f"  - Query embedding latency : {embed_ms_total / n:.2f} ms")
    print(f"  - Vector search latency   : {search_ms_total / n:.3f} ms")
    print(f"  - End-to-end query latency: {e2e_ms_total / n:.2f} ms")
    if rss_before is not None and rss_after_model is not None and rss_final is not None:
        print(
            f"\n10. Process Working Set (RSS): baseline={rss_before:.1f} MiB, "
            f"after_model={rss_after_model:.1f} MiB, after_index_and_queries={rss_final:.1f} MiB"
        )


if __name__ == "__main__":
    run_benchmarks()
