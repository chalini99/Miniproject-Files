
"""Command-line interface for MINISEARCH AI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.graph import build_search_graph
from src.agents.llm_adapter import LLMAdapter
from src.hybrid.hybrid_search import HybridSearchService
from src.rag.citation_manager import CitationManager
from src.rag.context_builder import ContextBuilder, DocumentStore
from src.rag.rag_pipeline import RAGPipeline


def create_pipeline() -> RAGPipeline:
    processed = ROOT / "dataset" / "processed"

    search_service = HybridSearchService.from_artifacts(
        inverted_index_path=processed / "inverted_index.json",
        faiss_index_path=processed / "faiss_index.faiss",
        faiss_metadata_path=processed / "faiss_metadata.json",
        lazy_semantic=True,
    )

    context_builder = ContextBuilder(
        DocumentStore(processed / "processed_documents.jsonl"),
        max_context_chars=12000,
    )

    return RAGPipeline(
        search_service=search_service,
        context_builder=context_builder,
        citation_manager=CitationManager(),
        answer_generator=LLMAdapter(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MINISEARCH AI - Agentic Hybrid Search"
    )
    parser.add_argument("--query", help="Search query")
    parser.add_argument(
        "--mode",
        choices=["bm25", "semantic", "hybrid", "weighted_hybrid"],
        default="hybrid",
    )
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    query = args.query or input("Enter your search query: ").strip()

    if not query:
        print("Please enter a non-empty query.")
        return 1

    try:
        graph = build_search_graph(create_pipeline())

        result = graph.invoke({
            "query": query,
            "mode": args.mode,
            "top_k": args.top_k,
        })

        print("\n========== MINISEARCH AI ==========")
        print(f"Query: {query}")
        print(f"Retrieval mode: {args.mode}")

        if result.get("error"):
            print(f"\nError: {result['error']}")
            return 1

        print("\nAnswer:\n")
        print(result.get("answer", "No answer generated."))

        print("\nVerified citations:")
        citations = result.get("citations", [])

        if citations:
            for citation in citations:
                print(f"- [{citation}]")
        else:
            print("- No verified citations.")

        print(
            "\nStatus:",
            "Abstained" if result.get("abstained") else "Completed",
        )
        print("===================================\n")
        return 0

    except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
        print(f"Application error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
