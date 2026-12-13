
"""LangGraph workflow for agentic hybrid search and RAG."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.agents.state import SearchAgentState
from src.rag.rag_pipeline import RAGPipeline


def build_search_graph(pipeline: RAGPipeline):
    """Build and compile the agentic search graph."""

    def analyze_query(state: SearchAgentState) -> SearchAgentState:
        query = state.get("query", "").strip()

        if not query:
            return {"error": "Query cannot be empty."}
        top_k = state.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 20:
            return {"error": "top_k must be an integer between 1 and 20."}
        try:
            mode = state.get("mode", "hybrid")
            from src.hybrid.hybrid_models import HybridMode

            HybridMode.parse(mode)
        except (TypeError, ValueError) as exc:
            return {"error": str(exc)}

        return {
            "query": query,
            "mode": mode,
            "top_k": top_k,
        }

    def execute_search(state: SearchAgentState) -> SearchAgentState:
        if state.get("error"):
            return {}

        try:
            result = pipeline.run(
                state["query"],
                mode=state.get("mode", "hybrid"),
                top_k=state.get("top_k", 5),
            )

            context_by_id = {
                document.doc_id: document
                for document in result.context.documents
            }

            retrieved_documents = []

            for item in result.search_response.results:
                document = context_by_id.get(item.doc_id)

                retrieved_documents.append({
                    "doc_id": item.doc_id,
                    "category": item.category or "unknown",
                    "final_score": item.final_score,
                    "final_rank": item.final_rank,
                    "bm25_rank": item.bm25_rank,
                    "bm25_score": item.bm25_score,
                    "semantic_rank": item.semantic_rank,
                    "semantic_similarity": item.semantic_similarity,
                    "retrieved_by": list(item.retrieved_by),
                    "contributions": [
                        {
                            "method": contribution.method,
                            "rank": contribution.rank,
                            "raw_score": contribution.raw_score,
                            "rrf_score": contribution.rrf_score,
                            "weight": contribution.weight,
                            "weighted_contribution": (
                                contribution.weighted_contribution
                            ),
                        }
                        for contribution in item.contributions
                    ],
                    "preview": (
                        document.text[:1500] if document else ""
                    ),
                })

            response = result.search_response

            return {
                "answer": result.answer,
                "citations": [
                    citation.doc_id for citation in result.citations
                ],
                "abstained": result.abstained,
                "reason": result.reason,
                "generation_error": result.generation_error,
                "generation_error_detail": result.generation_error_detail,
                "generation_error_type": result.generation_error_type,
                "fallback_used": result.fallback_used,
                "citation_validation_error": result.citation_validation_error,
                "retrieved_documents": retrieved_documents,
                "total_candidates": response.total_candidates,
                "timings": {
                    "bm25_ms": response.bm25_time_ms,
                    "semantic_ms": response.semantic_time_ms,
                    "fusion_ms": response.fusion_time_ms,
                    "total_ms": response.execution_time_ms,
                    "semantic_embedding_ms": response.semantic_embedding_time_ms,
                    "semantic_normalization_ms": response.semantic_normalization_time_ms,
                    "semantic_faiss_ms": response.semantic_faiss_time_ms,
                    "semantic_model_initialization_ms": response.semantic_model_initialization_time_ms,
                    "prompt_preparation_ms": result.prompt_preparation_time_ms,
                    "generation_ms": result.generation_time_ms,
                    "retry_ms": result.retry_time_ms,
                    "total_generation_ms": result.total_generation_time_ms,
                    "prompt_characters": result.prompt_characters,
                    "prompt_preparation_time_ms": result.prompt_preparation_time_ms,
                    "generation_error_type": result.generation_error_type,
                },
                "generation_time_ms": result.generation_time_ms,
                "retry_time_ms": result.retry_time_ms,
                "total_generation_time_ms": result.total_generation_time_ms,
                "retry_count": result.retry_count,
                "prompt_characters": result.prompt_characters,
            }

        except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
            return {
                "error": f"Search workflow failed: {exc}",
                "abstained": True,
            }

    def route_after_analysis(state: SearchAgentState) -> str:
        return "finish" if state.get("error") else "search"

    builder = StateGraph(SearchAgentState)

    builder.add_node("analyze_query", analyze_query)
    builder.add_node("execute_search", execute_search)

    builder.add_edge(START, "analyze_query")

    builder.add_conditional_edges(
        "analyze_query",
        route_after_analysis,
        {
            "finish": END,
            "search": "execute_search",
        },
    )

    builder.add_edge("execute_search", END)

    return builder.compile()
