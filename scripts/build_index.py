"""Phase 3 CLI script to build, save, validate, and summarize the InvertedIndex.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --force
    python scripts/build_index.py --validate-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing import (
    IndexBuildError,
    IndexStorageError,
    build_index_from_jsonl,
    compare_indexes,
    compute_index_statistics,
    format_index_statistics,
    load_index,
    save_index,
)

EXPECTED_DOCUMENT_COUNT = 1000


def get_paths() -> tuple[Path, Path]:
    """Return (processed_jsonl_path, index_json_path)."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    return (
        processed_dir / "processed_documents.jsonl",
        processed_dir / "inverted_index.json",
    )


def validate_saved_index(index_path: Path) -> bool:
    """Load an existing index JSON file, validate schema, and print statistics."""
    print(f"Validating existing inverted index at {index_path}...")
    try:
        loaded_index = load_index(index_path)
    except (FileNotFoundError, IndexStorageError) as exc:
        print(f"[FAIL] Validation failed: {exc}", file=sys.stderr)
        return False

    file_size = index_path.stat().st_size
    stats = compute_index_statistics(loaded_index, top_k=10)

    print(f"Documents loaded     : {stats.total_documents}")
    print(f"Unique vocabulary    : {stats.vocabulary_size}")
    print(f"Total postings       : {stats.total_term_document_pairs}")
    print(f"Index storage size   : {file_size:,} bytes ({file_size / (1024 * 1024):.2f} MiB)")
    print()
    print(format_index_statistics(stats))

    count_ok = stats.total_documents == EXPECTED_DOCUMENT_COUNT
    status = "PASSED" if count_ok else f"FAILED (expected {EXPECTED_DOCUMENT_COUNT} docs)"
    print(f"\nValidation Status: {status}")
    return count_ok


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Build, save, and validate the Phase 3 custom Inverted Index."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing dataset/processed/inverted_index.json.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate an existing saved index without rebuilding.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute Phase 3 index building and validation."""
    args = parse_args()
    jsonl_path, index_path = get_paths()

    if args.validate_only:
        return 0 if validate_saved_index(index_path) else 1

    if index_path.exists() and not args.force:
        print(
            f"[ABORTED] Index file already exists at {index_path}.\n"
            "No files were overwritten. Re-run with --force to rebuild, "
            "or --validate-only to check the existing index.",
            file=sys.stderr,
        )
        return 1

    print(f"Building inverted index from {jsonl_path}...")
    try:
        summary = build_index_from_jsonl(
            jsonl_path,
            progress_interval=200,
            progress_callback=lambda count: print(f"  Indexed {count} documents..."),
        )
    except (FileNotFoundError, IndexBuildError) as exc:
        print(f"[ERROR] Index build failed: {exc}", file=sys.stderr)
        return 1

    try:
        file_size = save_index(summary.index, index_path, force=args.force)
    except (FileExistsError, OSError) as exc:
        print(f"[ERROR] Failed to save index: {exc}", file=sys.stderr)
        return 1

    # Reload saved artifact and verify exact structural equivalence.
    try:
        reloaded = load_index(index_path)
    except (FileNotFoundError, IndexStorageError) as exc:
        print(f"[FAIL] Reload verification failed: {exc}", file=sys.stderr)
        return 1

    equivalent, diffs = compare_indexes(summary.index, reloaded)
    stats = compute_index_statistics(summary.index, top_k=10)

    print("\n=== Phase 3 Index Build Summary ===")
    print(f"Documents processed   : {summary.documents_processed}")
    print(f"Categories indexed    : {summary.categories_count}")
    print(f"Unique vocabulary size: {summary.vocabulary_size}")
    print(f"Total postings        : {summary.total_postings}")
    print(f"Index build time      : {summary.build_time_seconds:.4f} s")
    print(
        f"Index storage size    : {file_size:,} bytes ({file_size / (1024 * 1024):.2f} MiB)"
    )
    print(
        f"Save/reload equivalence: {'PASSED' if equivalent else 'FAILED: ' + '; '.join(diffs)}"
    )
    print()
    print(format_index_statistics(stats))

    is_valid = (
        summary.documents_processed == EXPECTED_DOCUMENT_COUNT
        and equivalent
    )
    print(f"\nValidation Status: {'PASSED' if is_valid else 'FAILED'}")
    return 0 if is_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
