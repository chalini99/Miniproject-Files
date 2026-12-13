"""Phase 7 CLI interface for independent Hugging Face + FAISS semantic search.

Usage examples:
    python scripts/semantic_search_cli.py --query "orbital spacecraft propulsion"
    python scripts/semantic_search_cli.py --query "encryption privacy keys" --top-k 5
    python scripts/semantic_search_cli.py --interactive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.semantic import SemanticSearchService
from src.vector_store import VectorStoreError

DEFAULT_INDEX_PATH = PROJECT_ROOT / "dataset" / "processed" / "faiss_index.faiss"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "faiss_metadata.json"


def _positive_int(raw_value: str) -> int:
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw_value!r}.") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("--top-k must be at least 1.")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Semantic search over MINISEARCH AI using FAISS + Hugging Face embeddings."
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Semantic search query string.",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=_positive_int,
        default=5,
        help="Number of top semantic matches to return (default: 5).",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Path to faiss_index.faiss (default: {DEFAULT_INDEX_PATH}).",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help=f"Path to faiss_metadata.json (default: {DEFAULT_METADATA_PATH}).",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run interactive semantic search prompt.",
    )
    return parser.parse_args(argv)


def _run_interactive_loop(service: SemanticSearchService, top_k: int) -> int:
    """Prompt for semantic queries interactively using the loaded FAISS index."""
    print(
        f"Interactive Semantic Search (top_k={top_k}, model={service.model.model_name}). "
        "Type 'exit' or 'quit' to stop."
    )
    while True:
        try:
            raw_query = input("\nsemantic> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive semantic search.")
            return 0

        if raw_query.strip().lower() in {"exit", "quit"}:
            print("Exiting interactive semantic search.")
            return 0

        response = service.search(raw_query, top_k=top_k)
        print()
        print(service.format_response(response))


def main(argv: list[str] | None = None) -> int:
    """Load persisted FAISS index + embedding model and run semantic search."""
    args = parse_args(argv)

    if args.query is None and not args.interactive:
        print(
            "[ERROR] Provide --query \"<text>\" or --interactive.",
            file=sys.stderr,
        )
        return 2

    try:
        service = SemanticSearchService.from_artifacts(
            args.index_path,
            args.metadata_path,
        )
    except FileNotFoundError as exc:
        print(
            f"[ERROR] {exc}\n"
            "Generate embeddings and build the FAISS index first:\n"
            "  python scripts/generate_embeddings.py\n"
            "  python scripts/build_vector_index.py",
            file=sys.stderr,
        )
        return 1
    except (VectorStoreError, OSError) as exc:
        print(
            f"[ERROR] Failed to initialize semantic search service: {exc}",
            file=sys.stderr,
        )
        return 1

    if args.interactive:
        return _run_interactive_loop(service=service, top_k=args.top_k)

    response = service.search(args.query, top_k=args.top_k)
    print(service.format_response(response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
