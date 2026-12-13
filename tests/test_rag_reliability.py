from pathlib import Path

import pytest

from src.agents.graph import build_search_graph
from src.agents.llm_adapter import LLMConnectionError, LLMTimeoutError
from src.hybrid.hybrid_models import HybridMode, HybridSearchItem, HybridSearchResponse
from src.rag.citation_manager import CitationManager
from src.rag.context_builder import (
    ContextDocument,
    DocumentStore,
    RAGContext,
)
from src.rag.rag_pipeline import RAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class _MockSearchService:
    def __init__(self, doc_ids=("doc_00001",)):
        self.doc_ids = doc_ids

    def search(self, query, *, mode=HybridMode.HYBRID, top_k=5):
        items = tuple(
            HybridSearchItem(
                doc_id=doc_id,
                category="technology",
                final_score=1.0,
                final_rank=rank,
                bm25_rank=rank,
                bm25_score=1.0,
                semantic_rank=rank,
                semantic_similarity=0.9,
                retrieved_by=("hybrid",),
                contributions=(),
                original_query=query,
            )
            for rank, doc_id in enumerate(self.doc_ids[:top_k], start=1)
        )
        return HybridSearchResponse(
            original_query=query,
            mode=mode,
            top_k=top_k,
            rrf_k=60,
            lexical_weight=0.5,
            semantic_weight=0.5,
            total_candidates=len(items),
            results=items,
            bm25_time_ms=1.0,
            semantic_time_ms=2.0,
            fusion_time_ms=0.5,
            execution_time_ms=3.5,
        )


class _StaticContextBuilder:
    def __init__(self, documents):
        self.documents = documents

    def build(self, _doc_ids):
        text = "\n--- SOURCE DOCUMENT ---\n".join(
            f"[{document.doc_id}]\n{document.text}"
            for document in self.documents
        )
        return RAGContext(
            text=text,
            documents=self.documents,
            missing_ids=(),
            total_characters=len(text),
        )


class _MockContextBuilder:
    def build(self, doc_ids):
        document = ContextDocument(
            doc_id="doc_00001",
            category="technology",
            text="Network failures can be caused by hardware faults.",
        )
        return RAGContext(
            text="[doc_00001]\nNetwork failures can be caused by hardware faults.",
            documents=(document,),
            missing_ids=(),
            total_characters=62,
        )


class _UncitableContextBuilder:
    def build(self, _doc_ids):
        document = ContextDocument(
            doc_id="source_1",
            category="technology",
            text="Network failures can be caused by hardware faults.",
        )
        return RAGContext(
            text="[source_1]\nNetwork failures can be caused by hardware faults.",
            documents=(document,),
            missing_ids=(),
            total_characters=60,
        )


def test_rag_generation_success_preserves_answer_and_citation():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: "- Hardware faults can cause failures [doc_00001].",
    )

    result = pipeline.run("network failures")

    assert result.abstained is False
    assert result.fallback_used is False
    assert result.generation_error is False
    assert [citation.doc_id for citation in result.citations] == ["doc_00001"]


def test_prompt_requires_mutually_exclusive_grounded_answer_or_abstention():
    context = _MockContextBuilder().build(["doc_00001"])

    prompt = RAGPipeline.build_prompt("network failures", context)

    assert "Choose exactly one response mode" in prompt
    assert "Do not include an insufficiency or abstention statement." in prompt
    assert "Do not add a heading" in prompt
    assert "separate citations list" in prompt
    assert "Natural paraphrasing is allowed" in prompt
    assert "immediately after each factual statement" in prompt
    assert "Do not infer familiar fields or uses." in prompt
    assert "exactly one concise factual sentence" in prompt
    assert "return one concise" in prompt
    assert "Never combine them." in prompt
    assert "hardware/software/human error" not in prompt.lower()
    assert "[doc_12345]" not in prompt


def test_actual_graphics_documents_are_limited_but_relevant():
    store = DocumentStore(
        PROJECT_ROOT / "dataset" / "processed" / "processed_documents.jsonl"
    )
    doc_ids = (
        "doc_00086",
        "doc_00073",
        "doc_00272",
        "doc_00099",
        "doc_00053",
    )
    documents = tuple(store.get(doc_id) for doc_id in doc_ids)
    assert all(document is not None for document in documents)
    context = _StaticContextBuilder(documents).build(doc_ids)
    generated_prompts = []
    pipeline = RAGPipeline(
        _MockSearchService(doc_ids),
        _StaticContextBuilder(documents),
        CitationManager(),
        lambda prompt: (
            generated_prompts.append(prompt)
            or (
                "- A graphics library can produce simple geometric forms "
                "[doc_00086]."
            )
        ),
    )

    result = pipeline.run("What are the applications of computer graphics?")

    assert generated_prompts
    assert result.abstained is False
    assert result.fallback_used is False
    assert [citation.doc_id for citation in result.citations] == ["doc_00086"]
    assert "geometric forms" in result.answer
    assert len(context.documents) == 5


def test_actual_network_failure_results_abstain_without_calling_llm():
    store = DocumentStore(
        PROJECT_ROOT / "dataset" / "processed" / "processed_documents.jsonl"
    )
    doc_ids = (
        "doc_00371",
        "doc_00142",
        "doc_00237",
        "doc_00139",
        "doc_00244",
    )
    documents = tuple(store.get(doc_id) for doc_id in doc_ids)
    assert all(document is not None for document in documents)
    calls = []
    search_service = _MockSearchService(doc_ids)
    pipeline = RAGPipeline(
        search_service,
        _StaticContextBuilder(documents),
        CitationManager(),
        lambda prompt: calls.append(prompt) or (
            "Hardware, software, and human error commonly cause "
            "network failures [doc_00371]."
        ),
    )

    result = pipeline.run("What are the common causes of computer network failures?")

    assert result.abstained is True
    assert "hardware" not in result.answer.lower()
    assert "software" not in result.answer.lower()
    assert "human error" not in result.answer.lower()
    assert calls == []
    assert tuple(item.doc_id for item in result.search_response.results) == doc_ids
    assert tuple(document.doc_id for document in result.context.documents) == doc_ids
    assert result.retry_count == 0
    assert result.fallback_used is False


def test_directly_relevant_evidence_allows_grounded_answer():
    context_builder = _StaticContextBuilder((
        ContextDocument(
            doc_id="doc_00001",
            category="technology",
            text=(
                "Network failures can be caused by router hardware faults "
                "that interrupt network connections."
            ),
        ),
    ))
    pipeline = RAGPipeline(
        _MockSearchService(),
        context_builder,
        CitationManager(),
        lambda _prompt: (
            "- Router hardware faults can interrupt network connections "
            "[doc_00001]."
        ),
    )

    result = pipeline.run("What are common causes of network failures?")

    assert result.abstained is False
    assert result.fallback_used is False
    assert [citation.doc_id for citation in result.citations] == ["doc_00001"]


def test_citation_format_failure_retries_once_and_accepts_paraphrase():
    long_response = "\n".join(
        "- Hardware faults can cause network failures [doc_00001]."
        for _ in range(4)
    )
    responses = iter((
        long_response,
        "- Network interruptions can result from hardware faults [doc_00001].",
    ))
    result = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: next(responses),
    ).run("network failures")

    assert result.retry_count == 1
    assert result.fallback_used is False
    assert result.citation_validation_error is False
    assert result.answer.startswith("- Network interruptions")
    assert [citation.doc_id for citation in result.citations] == ["doc_00001"]


def test_keyword_overlap_without_supporting_relation_skips_generation():
    calls = []
    context_builder = _StaticContextBuilder((
        ContextDocument(
            doc_id="doc_00001",
            category="misc",
            text=(
                "The document mentions widget configuration and related "
                "settings, but contains no explanation or supporting detail."
            ),
        ),
    ))
    pipeline = RAGPipeline(
        _MockSearchService(),
        context_builder,
        CitationManager(),
        lambda prompt: calls.append(prompt) or (
            "Widget configuration is generally used to improve performance "
            "[doc_00001]."
        ),
    )

    result = pipeline.run("Explain widget configuration")

    assert result.abstained is True
    assert calls == []
    assert result.retry_count == 0


def test_generated_abstention_is_accepted_without_retry():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: (
            "The retrieved documents do not contain enough directly relevant "
            "evidence to answer this question."
        ),
    )

    result = pipeline.run("network failures")

    assert result.abstained is True
    assert result.citation_validation_error is False
    assert result.retry_count == 0
    assert result.fallback_used is False
    assert result.citations == ()


def test_mixed_answer_and_abstention_is_replaced_with_safe_abstention():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: (
            "Hardware faults can cause failures [doc_00001].\n"
            "The retrieved evidence is insufficient [doc_00001]."
        ),
    )

    result = pipeline.run("network failures")

    assert result.abstained is True
    assert result.answer.startswith("The retrieved documents do not contain")
    assert "Hardware faults" not in result.answer
    assert result.retry_count == 0
    assert result.citations == ()


def test_invalid_abstention_citation_is_rejected_without_retry():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: (
            "The retrieved evidence is insufficient [doc_99999]."
        ),
    )

    result = pipeline.run("network failures")

    assert result.abstained is True
    assert result.citation_validation_error is True
    assert result.citations == ()
    assert result.retry_count == 0


def test_rag_generation_failure_uses_readable_raw_excerpt_fallback():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: (_ for _ in ()).throw(LLMConnectionError("private endpoint data")),
    )

    result = pipeline.run("network failures")

    assert result.generation_error is True
    assert result.generation_error_type == "connection_error"
    assert result.generation_error_detail == "LLM service is unavailable."
    assert result.fallback_used is True
    assert result.retry_count == 0
    assert "\\n" not in result.answer
    assert "[doc_00001]" in result.answer
    assert "not a generated answer" in result.answer


def test_langgraph_propagates_errors_and_fallback_state():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: (_ for _ in ()).throw(TimeoutError("timeout")),
    )
    graph = build_search_graph(pipeline)

    result = graph.invoke({"query": "network failures", "mode": "hybrid", "top_k": 5})

    assert result["fallback_used"] is True
    assert result["generation_error"] is True
    assert result["generation_error_detail"] == "LLM request timed out."
    assert result["generation_error_type"] == "timeout"
    assert result["timings"]["total_ms"] == 3.5
    assert result["timings"]["total_generation_ms"] == (
        result["generation_time_ms"] + result["retry_time_ms"]
    )
    assert result["total_generation_time_ms"] == result["timings"]["total_generation_ms"]


def test_missing_citation_is_distinct_from_generation_failure():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: "A factual answer without any citation.",
    )

    result = pipeline.run("network failures")

    assert result.generation_error is False
    assert result.citation_validation_error is True
    assert result.fallback_used is True
    assert result.generation_error is False
    assert "no valid source citations" in (result.reason or "").lower()


def test_citation_retry_preserves_a_valid_generated_answer():
    responses = iter([
        "A factual answer without a citation.",
        "- Network failures can be caused by hardware faults [doc_00001].",
    ])
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: next(responses),
    )

    result = pipeline.run("network failures")

    assert result.fallback_used is False
    assert result.citation_validation_error is False
    assert result.generation_error is False
    assert "[doc_00001]" in result.answer
    assert result.retry_count == 1
    assert result.total_generation_time_ms == (
        result.generation_time_ms + result.retry_time_ms
    )


def test_rag_reports_generation_retry_and_prompt_metrics():
    responses = iter([
        "A factual answer without a citation.",
        "- Hardware faults can cause failures [doc_00001].",
    ])
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: next(responses),
    )

    result = pipeline.run("network failures")

    assert result.retry_count == 1
    assert result.retry_time_ms >= 0.0
    assert result.generation_time_ms >= 0.0
    assert result.prompt_preparation_time_ms >= 0.0
    assert result.prompt_characters > 0


def test_placeholder_answer_is_retried_and_rejected():
    responses = iter([
        "Hardware faults [doc_00001]. One concise supported answer.",
        "Hardware faults [doc_00001]. One short supported conclusion.",
    ])
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: next(responses),
    )

    result = pipeline.run("network failures")

    assert result.retry_count == 1
    assert result.fallback_used is True
    assert result.citation_validation_error is True


def test_mixed_valid_and_non_document_citations_are_rejected():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: (
            "Hardware faults [doc_00001] "
            "and cache behavior [tamminen et al, 1984]."
        ),
    )

    result = pipeline.run("network failures")

    assert result.citation_validation_error is True
    assert result.fallback_used is True


def test_retry_generation_failure_is_classified_and_sanitized():
    calls = iter((
        "An answer without citations.",
        LLMTimeoutError("secret internal detail"),
    ))

    def generate(_prompt):
        response = next(calls)
        if isinstance(response, Exception):
            raise response
        return response

    result = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        generate,
    ).run("network failures")

    assert result.retry_count == 1
    assert result.generation_error is True
    assert result.generation_error_type == "timeout"
    assert result.generation_error_detail == "LLM request timed out."
    assert "secret internal detail" not in result.generation_error_detail
    assert result.fallback_used is True
    assert result.retry_time_ms >= 0.0
    assert result.total_generation_time_ms == (
        result.generation_time_ms + result.retry_time_ms
    )


def test_retry_citation_failure_falls_back_without_generation_error():
    responses = iter((
        "An answer without citations.",
        "A claim with an unknown source [doc_99999].",
    ))
    result = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: next(responses),
    ).run("network failures")

    assert result.retry_count == 1
    assert result.generation_error is False
    assert result.citation_validation_error is True
    assert "invalid citations" in (result.reason or "").lower()
    assert result.fallback_used is True
    assert [citation.doc_id for citation in result.citations] == ["doc_00001"]


def test_invalid_citation_is_distinguished_from_missing_citation():
    result = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: "A claim with an unknown source [doc_99999].",
    ).run("network failures")

    assert result.citation_validation_error is True
    assert "invalid citations" in (result.reason or "").lower()
    assert result.fallback_used is True


def test_unexpected_programming_error_is_not_converted_to_fallback():
    pipeline = RAGPipeline(
        _MockSearchService(),
        _MockContextBuilder(),
        CitationManager(),
        lambda _prompt: (_ for _ in ()).throw(RuntimeError("programming bug")),
    )

    with pytest.raises(RuntimeError, match="programming bug"):
        pipeline.run("network failures")


def test_retry_failure_with_uncitable_fallback_has_initialized_error_type():
    responses = iter(("An answer without citations.", LLMTimeoutError("timeout")))

    def generate(_prompt):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    result = RAGPipeline(
        _MockSearchService(),
        _UncitableContextBuilder(),
        CitationManager(),
        generate,
    ).run("network failures")

    assert result.abstained is True
    assert result.generation_error is True
    assert result.generation_error_type == "timeout"
    assert result.retry_count == 1
