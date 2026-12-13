"""Phase 4–6 CLI interface powered by the UnifiedSearchService.

Usage examples:
    python scripts/search_cli.py --query "python"
    python scripts/search_cli.py --query "python machine" --mode AND
    python scripts/search_cli.py --query "space orbit" --ranking tfidf
    python scripts/search_cli.py --query "space orbit" --ranking bm25 --limit 5
    python scripts/search_cli.py --interactive
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.indexing import IndexStorageError
from src.search import (
    SearchMode,
    SearchRequest,
    UnifiedRankingMethod,
    UnifiedSearchService,
)

DEFAULT_INDEX_PATH = PROJECT_ROOT / "dataset" / "processed" / "inverted_index.json"


def _positive_int(raw_value: str) -> int:
    """Parse a strictly positive integer CLI argument."""
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Expected an integer for --limit, got {raw_value!r}."
        ) from exc
    if value < 1:
        raise argparse.ArgumentTypeError("--limit must be at least 1.")
    return value


def _search_mode_type(raw_value: str) -> SearchMode:
    """Parse case-insensitive AND/OR mode argument."""
    try:
        return SearchMode.parse(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _ranking_type(raw_value: str) -> UnifiedRankingMethod:
    """Parse case-insensitive ranking option: none, tfidf, or bm25."""
    try:
        return UnifiedRankingMethod.parse(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Search MINISEARCH AI using the saved InvertedIndex."
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default=None,
        help="Keyword search query string.",
    )
    parser.add_argument(
        "--mode",
        "-m",
        type=_search_mode_type,
        default=SearchMode.OR,
        help="Boolean matching mode: AND or OR (default: OR).",
    )
    parser.add_argument(
        "--ranking",
        "-r",
        type=_ranking_type,
        default=UnifiedRankingMethod.NONE,
        help="Relevance ranking method: none, tfidf, or bm25 (default: none).",
    )
    parser.add_argument(
        "--limit",
        "-n",
        type=_positive_int,
        default=None,
        help="Optional maximum number of results to display.",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help=f"Path to saved inverted_index.json (default: {DEFAULT_INDEX_PATH}).",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run interactive search prompt (reuses loaded index).",
    )
    return parser.parse_args(argv)


def _execute_and_format(
    service: UnifiedSearchService,
    query: str,
    mode: SearchMode,
    ranking: UnifiedRankingMethod,
    limit: int | None,
) -> str:
    """Execute search via ``UnifiedSearchService`` and format the response."""
    request = SearchRequest(
        query=query,
        mode=mode,
        ranking=ranking,
        limit=limit,
    )
    response = service.search(request)
    return service.format_response(response)


def _run_interactive_loop(
    service: UnifiedSearchService,
    default_mode: SearchMode,
    ranking: UnifiedRankingMethod,
    limit: int | None,
) -> int:
    """Prompt for queries interactively using the already-loaded index."""
    print(
        f"Interactive Search (mode={default_mode.value}, ranking={ranking.value}). "
        "Type 'exit' or 'quit' to stop."
    )
    while True:
        try:
            raw_query = input("\nsearch> ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting interactive search.")
            return 0

        if raw_query.strip().lower() in {"exit", "quit"}:
            print("Exiting interactive search.")
            return 0

        print()
        print(
            _execute_and_format(
                service=service,
                query=raw_query,
                mode=default_mode,
                ranking=ranking,
                limit=limit,
            )
        )


def main(argv: list[str] | None = None) -> int:
    """Load the saved inverted index once and execute unified search."""
    args = parse_args(argv)

    if args.query is None and not args.interactive:
        print(
            "[ERROR] Provide --query \"<terms>\" or --interactive.",
            file=sys.stderr,
        )
        return 2

    index_path: Path = args.index_path
    try:
        service = UnifiedSearchService.from_index_file(index_path)
    except FileNotFoundError:
        print(
            f"[ERROR] Saved index file not found: {index_path}\n"
            "Build it first by running: python scripts/build_index.py",
            file=sys.stderr,
        )
        return 1
    except (IndexStorageError, OSError) as exc:
        print(
            f"[ERROR] Failed to load inverted index from {index_path}: {exc}",
            file=sys.stderr,
        )
        return 1

    if args.interactive:
        return _run_interactive_loop(
            service=service,
            default_mode=args.mode,
            ranking=args.ranking,
            limit=args.limit,
        )

    print(
        _execute_and_format(
            service=service,
            query=args.query,
            mode=args.mode,
            ranking=args.ranking,
            limit=args.limit,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
