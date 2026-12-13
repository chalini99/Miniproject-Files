"""Phase 3 benchmarks for custom HashMap and InvertedIndex performance.

Measures using ``time.perf_counter()`` against the 1,000-document processed dataset:
    1. HashMap insertion time
    2. HashMap lookup time
    3. InvertedIndex construction time
    4. Exact-term lookup time
    5. Index serialization time
    6. Serialized index file size

Note:
    Benchmark timings depend on hardware, CPU frequency, OS filesystem caching,
    Python runtime version, and dataset size.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing import (
    HashMap,
    build_index_from_jsonl,
    save_index,
)


def run_benchmarks() -> None:
    """Execute HashMap and InvertedIndex benchmarks and print measured results."""
    jsonl_path = PROJECT_ROOT / "dataset" / "processed" / "processed_documents.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {jsonl_path}. Run Phase 2 first."
        )

    print("=== MINISEARCH AI — Phase 3 Benchmarks ===")
    print(f"Dataset: {jsonl_path}")

    # 3. Inverted Index construction time (1,000 processed documents)
    build_summary = build_index_from_jsonl(jsonl_path, progress_interval=0)
    index = build_summary.index
    vocabulary = index.get_vocabulary()

    # 1. HashMap insertion time (insert every vocabulary term -> df)
    hashmap: HashMap[int] = HashMap[int](initial_capacity=16)
    hm_insert_start = time.perf_counter()
    for idx_val, term in enumerate(vocabulary):
        hashmap.put(term, idx_val)
    hm_insert_elapsed = time.perf_counter() - hm_insert_start

    # 2. HashMap lookup time (lookup every vocabulary term)
    hm_lookup_start = time.perf_counter()
    found_count = 0
    for term in vocabulary:
        if hashmap.get(term) is not None:
            found_count += 1
    hm_lookup_elapsed = time.perf_counter() - hm_lookup_start

    # 4. Exact-term lookup time on InvertedIndex (every vocabulary term)
    idx_lookup_start = time.perf_counter()
    total_postings_fetched = 0
    for term in vocabulary:
        total_postings_fetched += len(index.search_exact(term))
    idx_lookup_elapsed = time.perf_counter() - idx_lookup_start

    # 5 & 6. Index serialization time and file size (using temporary directory)
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_index_path = Path(tmp_dir) / "benchmark_inverted_index.json"
        serialize_start = time.perf_counter()
        file_size_bytes = save_index(index, tmp_index_path, force=True)
        serialize_elapsed = time.perf_counter() - serialize_start

    vocab_len = len(vocabulary)
    print("\nMeasured Results:")
    print(f"  Documents indexed            : {build_summary.documents_processed}")
    print(f"  Vocabulary size              : {vocab_len}")
    print(f"  Total postings               : {build_summary.total_postings}")
    print(
        f"  1. HashMap insertion time    : {hm_insert_elapsed:.6f} s "
        f"({vocab_len} keys, {(hm_insert_elapsed / vocab_len) * 1e6:.2f} us/key)"
    )
    print(
        f"  2. HashMap lookup time       : {hm_lookup_elapsed:.6f} s "
        f"({found_count}/{vocab_len} hits, {(hm_lookup_elapsed / vocab_len) * 1e6:.2f} us/key)"
    )
    print(
        f"  3. Index construction time   : {build_summary.build_time_seconds:.6f} s "
        f"({build_summary.documents_processed} docs)"
    )
    print(
        f"  4. Exact-term lookup time    : {idx_lookup_elapsed:.6f} s "
        f"({vocab_len} lookups, {total_postings_fetched} postings returned, "
        f"{(idx_lookup_elapsed / vocab_len) * 1e6:.2f} us/term)"
    )
    print(f"  5. Index serialization time  : {serialize_elapsed:.6f} s")
    print(
        f"  6. Serialized index file size: {file_size_bytes:,} bytes "
        f"({file_size_bytes / (1024 * 1024):.2f} MiB)"
    )
    print(
        "\nNote: Benchmark results depend on hardware, OS, Python version, "
        "storage I/O speed, and dataset size."
    )


if __name__ == "__main__":
    run_benchmarks()
