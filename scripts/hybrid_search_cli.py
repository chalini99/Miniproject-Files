"""Phase 8 CLI interface for Hybrid Search (BM25 + FAISS Semantic + RRF).

Usage examples:
    python scripts/hybrid_search_cli.py --query "space orbit" --mode hybrid
    python scripts/hybrid_search_cli.py --query "space orbit" --mode weighted_hybrid --lexical-weight 0.6 --semantic-weight 0.4
    python scripts/hybrid_search_cli.py --query "space orbit" --mode bm25 --top-k 5
    python scripts/hybrid_search_cli.py --query "orbital spacecraft" --mode semantic --top-k 5
    python scripts/hybrid_search_cli.py --interactive
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid import (
    HybridMode,
    HybridSearchRequest,
    HybridSearchService,
)
from src.indexing import IndexStorageError

PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
DEFAULT_INVERTED_INDEX_PATH = PROCESSED_DIR / "inverted_index.json"
DEFAULT_FAISS_INDEX_PATH = PROCESSED_DIR / "faiss_index.faiss"
DEFAULT_FAISS_METADATA_PATH = PROCESSED_DIR / "faiss_metadata.json"


def _positive_int(raw_value: str) -> int:
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw_value!r}.") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("Value must be at least 1.")
    return value


def _non_negative_float(raw_value: str) -> float:
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected float, got {raw_value!r}.") from exc
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError("Weight must be a finite number >= 0.0.")
    return value


def _hybrid_mode_type(raw_value: str) -> HybridMode:
    try:
        return HybridMode.parse(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Hybrid search over MINISEARCH AI (BM25 + FAISS + RRF)."
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Search query string.",
    )
    parser.add_argument(
        "--mode",
        "-m",
        type=_hybrid_mode_type,
        default=HybridMode.HYBRID,
        help="Retrieval mode: bm25, semantic, hybrid, or weighted_hybrid (default: hybrid).",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=_positive_int,
        default=5,
        help="Number of top results to return (default: 5).",
    )
    parser.add_argument(
        "--lexical-weight",
        type=_non_negative_float,
        default=0.5,
        help="Lexical (BM25) weight alpha for weighted_hybrid mode (default: 0.5).",
    )
    parser.add_argument(
        "--semantic-weight",
        type=_non_negative_float,
        default=0.5,
        help="Semantic (FAISS) weight beta for weighted_hybrid mode (default: 0.5).",
    )
    parser.add_argument(
        "--rrf-k",
        type=_positive_int,
        default=60,
        help="RRF smoothing constant k (default: 60).",
    )
    parser.add_argument(
        "--candidate-k",
        type=_positive_int,
        default=None,
        help="Optional candidate pool depth retrieved from each engine before RRF.",
    )
    parser.add_argument(
        "--inverted-index-path",
        type=Path,
        default=DEFAULT_INVERTED_INDEX_PATH,
        help=f"Path to inverted_index.json (default: {DEFAULT_INVERTED_INDEX_PATH}).",
    )
    parser.add_argument(
        "--faiss-index-path",
        type=Path,
        default=DEFAULT_FAISS_INDEX_PATH,
        help=f"Path to faiss_index.faiss (default: {DEFAULT_FAISS_INDEX_PATH}).",
    )
    parser.add_argument(
        "--faiss-metadata-path",
        type=Path,
        default=DEFAULT_FAISS_METADATA_PATH,
        help=f"Path to faiss_metadata.json (default: {DEFAULT_FAISS_METADATA_PATH}).",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run interactive hybrid search loop reusing loaded artifacts.",
    )
    return parser.parse_args(argv)


def _execute_query(
    service: HybridSearchService,
    query: str,
    args: argparse.Namespace,
) -> str:
    request = HybridSearchRequest(
        query=query,
        mode=args.mode,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        lexical_weight=args.lexical_weight,
        semantic_weight=args.semantic_weight,
        candidate_k=args.candidate_k,
    )
    response = service.search(request)
    return service.format_response(response)


def _run_interactive_loop(
    service: HybridSearchService,
    args: argparse.Namespace,
) -> int:
    print(
        f"Interactive Hybrid Search (mode={args.mode.value}, top_k={args.top_k}, "
        f"rrf_k={args.rrf_k}). Type 'exit' or 'quit' to stop."
    )
    while True:
        try:
            raw_query = input("\nhybrid> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive hybrid search.")
            return 0

        if raw_query.strip().lower() in {"exit", "quit"}:
            print("Exiting interactive hybrid search.")
            return 0

        try:
            print()
            print(_execute_query(service, raw_query, args))
        except (OSError, ValueError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Load artifacts once and execute hybrid search."""
    args = parse_args(argv)

    if args.query is None and not args.interactive:
        print(
            "[ERROR] Provide --query \"<text>\" or --interactive.",
            file=sys.stderr,
        )
        return 2

    if args.mode is HybridMode.WEIGHTED_HYBRID and (
        args.lexical_weight + args.semantic_weight
    ) <= 0.0:
        print(
            "[ERROR] At least one of --lexical-weight or --semantic-weight must be > 0.0 "
            "for weighted_hybrid mode.",
            file=sys.stderr,
        )
        return 2

    try:
        service = HybridSearchService.from_artifacts(
            inverted_index_path=args.inverted_index_path,
            faiss_index_path=args.faiss_index_path,
            faiss_metadata_path=args.faiss_metadata_path,
            lazy_semantic=True,
        )
    except (FileNotFoundError, IndexStorageError, OSError) as exc:
        print(f"[ERROR] Failed to initialize hybrid search service: {exc}", file=sys.stderr)
        return 1

    if args.interactive:
        return _run_interactive_loop(service, args)

    try:
        print(_execute_query(service, args.query, args))
    except (TypeError, ValueError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
