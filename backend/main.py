
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, StrictInt

from src.agents.graph import build_search_graph
from src.agents.llm_adapter import LLMAdapter
from src.hybrid.hybrid_models import HybridMode
from src.hybrid.hybrid_search import HybridSearchService
from src.rag.citation_manager import CitationManager
from src.rag.context_builder import ContextBuilder, DocumentStore
from src.rag.rag_pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset" / "processed"

app = FastAPI(
    title="MINISEARCH AI",
    description="Agentic Hybrid Search and RAG API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://miniproject-files-1.onrender.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

search_service = HybridSearchService.from_artifacts(
    inverted_index_path=DATA / "inverted_index.json",
    faiss_index_path=DATA / "faiss_index.faiss",
    faiss_metadata_path=DATA / "faiss_metadata.json",
    lazy_semantic=True,
)

document_store = DocumentStore(
    DATA / "processed_documents.jsonl"
)

pipeline = RAGPipeline(
    search_service=search_service,
    context_builder=ContextBuilder(document_store),
    citation_manager=CitationManager(),
    answer_generator=LLMAdapter(),
)

search_graph = build_search_graph(pipeline)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    mode: str = "hybrid"
    top_k: StrictInt = Field(default=5, ge=1, le=20)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "application": "MINISEARCH AI",
    }


@app.get("/api/documents")
def list_documents(
    offset: int = 0,
    limit: int = 20,
    category: str | None = None,
    search: str | None = None,
):
    try:
        documents, total = document_store.list(
            offset=offset,
            limit=limit,
            category=category,
            search=search,
        )
        return {
            "documents": documents,
            "total": total,
            "offset": offset,
            "limit": limit,
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    document = document_store.get(doc_id)
    if document is None:
        raise HTTPException(
            status_code=404,
            detail=f"Document {doc_id} was not found.",
        )

    original_path = DATA.parent / "documents" / f"{doc_id}.txt"
    original_text = (
        original_path.read_text(encoding="utf-8")
        if original_path.is_file()
        else document.text
    )
    return {
        "doc_id": document.doc_id,
        "category": document.category,
        "text": original_text,
        "text_length": len(original_text),
    }


@app.post("/api/search")
def search(request: SearchRequest):
    try:
        mode = HybridMode.parse(request.mode)

        result = search_graph.invoke({
            "query": request.query,
            "mode": mode.value,
            "top_k": request.top_k,
        })

        if result.get("error"):
            raise HTTPException(
                status_code=400,
                detail=result["error"],
            )

        citations = []

        for doc_id in result.get("citations", []):
            document = document_store.get(doc_id)

            citations.append({
                "doc_id": doc_id,
                "category": (
                    document.category if document else "unknown"
                ),
            })

        
        return {
            "query": request.query,
            "mode": mode.value,
            "answer": result.get("answer", ""),
            "citations": citations,
            "abstained": result.get("abstained", False),
            "reason": result.get("reason"),
            "generation_error": result.get("generation_error", False),
            "generation_error_detail": result.get("generation_error_detail"),
            "fallback_used": result.get("fallback_used", False),
            "citation_validation_error": result.get(
                "citation_validation_error", False
            ),
            "generation_time_ms": result.get("generation_time_ms", 0.0),
            "retry_time_ms": result.get("retry_time_ms", 0.0),
            "total_generation_time_ms": result.get(
                "total_generation_time_ms", 0.0
            ),
            "retry_count": result.get("retry_count", 0),
            "prompt_characters": result.get("prompt_characters", 0),
            "prompt_preparation_time_ms": result.get(
                "prompt_preparation_time_ms", 0.0
            ),
            "generation_error_type": result.get(
                "generation_error_type"
            ),
            "retrieved_documents": result.get(
                "retrieved_documents", []
            ),
            "total_candidates": result.get("total_candidates", 0),
            "timings": result.get("timings", {}),
            "error": None,
        }


    except HTTPException:
        raise
    except (ValueError, RuntimeError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc
