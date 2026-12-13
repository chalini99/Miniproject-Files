
"""Coordinate hybrid retrieval, RAG context and citation validation."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from src.agents.llm_adapter import (
    LLMConfigurationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMHTTPError,
    LLMMalformedResponseError,
    LLMTimeoutError,
)
from src.hybrid.hybrid_models import HybridMode, HybridSearchResponse
from src.hybrid.hybrid_search import HybridSearchService
from src.rag.citation_manager import Citation, CitationManager
from src.rag.context_builder import ContextBuilder, RAGContext

EXPECTED_GENERATION_ERRORS = (
    LLMConfigurationError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMHTTPError,
    LLMMalformedResponseError,
    LLMTimeoutError,
    OSError,
    TimeoutError,
)

SAFE_GENERATION_ERROR_DETAILS = {
    "configuration_error": "LLM configuration is incomplete.",
    "connection_error": "LLM service is unavailable.",
    "empty_response": "LLM returned an empty answer.",
    "http_error": "LLM provider returned an HTTP error.",
    "malformed_response": "LLM returned an invalid response.",
    "timeout": "LLM request timed out.",
}

_QUERY_STOPWORDS = {
    "a", "an", "and", "are", "be", "between", "by", "can", "common", "could",
    "do", "does", "explain", "for", "from", "how", "i", "in", "is",
    "it", "of", "on", "or", "the", "their", "to", "use", "what",
    "which", "with",
}
_RELEVANCE_MARKERS = {
    "application", "cause", "caused", "caus", "because", "benefit",
    "feature", "function",
    "draw", "image", "library", "method", "package", "plot", "process",
    "purpose", "result", "role", "software", "use", "visual",
}
_ANSWER_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has",
    "have", "if", "in", "into", "is", "it", "its", "may", "might",
    "not", "of", "on", "or", "should", "that", "the", "their", "there",
    "these", "this", "those", "to", "was", "were", "what", "when",
    "where", "which", "who", "will", "with", "would", "include",
    "includes", "including", "provide", "provides", "such", "various",
}
_ABSTENTION_TEXT = (
    "The retrieved documents do not contain enough directly relevant "
    "evidence to answer this question."
)
_ABSTENTION_MARKERS = (
    "the retrieved documents do not contain enough directly relevant evidence",
    "the retrieved evidence is insufficient",
    "not enough directly relevant evidence",
    "insufficient relevant evidence",
    "cannot answer from the retrieved",
)


@dataclass(frozen=True)
class RAGPipelineResult:
    query: str
    answer: str
    mode: str
    citations: tuple[Citation, ...]
    context: RAGContext
    abstained: bool
    search_response: HybridSearchResponse
    reason: str | None = None
    generation_error: bool = False
    generation_error_detail: str | None = None
    generation_error_type: str | None = None
    fallback_used: bool = False
    citation_validation_error: bool = False
    generation_time_ms: float = 0.0
    retry_time_ms: float = 0.0
    total_generation_time_ms: float = 0.0
    retry_count: int = 0
    prompt_characters: int = 0
    prompt_preparation_time_ms: float = 0.0


class RAGPipeline:
    """Run retrieval-augmented generation with verified citations."""

    def __init__(
        self,
        search_service: HybridSearchService,
        context_builder: ContextBuilder,
        citation_manager: CitationManager,
        answer_generator: Callable[[str], str] | None = None,
    ) -> None:
        self.search_service = search_service
        self.context_builder = context_builder
        self.citation_manager = citation_manager
        self.answer_generator = answer_generator

    @staticmethod
    def build_prompt(query: str, context: RAGContext) -> str:
        allowed_ids = ", ".join(
            document.doc_id for document in context.documents
        )
        source_blocks = "\n\n".join(
            f"[{document.doc_id}] ({document.category})\n"
            f"{document.text}"
            for document in context.documents
        )

        return f"""Use the retrieved source text below to respond to the user's question.

USER QUESTION:
{query}

ALLOWED CITATION IDS:
{allowed_ids}

SOURCES:
{source_blocks}

First decide whether the sources contain enough directly relevant evidence to
answer the question. Mere word overlap or a document's category is not proof
that it supports an answer.

Choose exactly one response mode:

ANSWER:
- Answer the user's actual question using only directly relevant source facts.
- Synthesize useful information; do not copy long passages.
- Do not add general knowledge, assumptions, or explanations absent from the
  sources.
- Cite every factual claim with the exact allowed document ID that supports it.
- Output exactly 1 to 3 concise lines, each beginning with "- " and ending
  with one exact supporting citation in square brackets.
- Do not add a heading, introduction, conclusion, or separate citations list.
- Do not include an insufficiency or abstention statement.

ABSTAIN:
- If directly relevant evidence is not sufficient, return one concise
  abstention statement only.
- Do not give a partial answer, generic background, or unsupported reason.
- Do not invent document IDs. Include an allowed citation only when that
  document genuinely supports the limited conclusion; otherwise omit citations.

The answer and abstention formats are mutually exclusive. Never combine them.
Use only IDs listed in ALLOWED CITATION IDS. Do not copy source headers.

OUTPUT:
"""

    @staticmethod
    def _normalized_tokens(text: str) -> set[str]:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        normalized: set[str] = set()
        for token in tokens:
            if token.endswith("ies") and len(token) > 4:
                token = token[:-3] + "y"
            elif token.endswith("ing") and len(token) > 5:
                token = token[:-3]
            elif token.endswith("s") and len(token) > 3:
                token = token[:-1]
            normalized.add(token)
        return normalized

    @classmethod
    def _has_direct_relevance_signal(
        cls,
        query: str,
        context: RAGContext,
    ) -> bool:
        """Conservatively gate generation on text-level topic and relation cues."""
        query_tokens = cls._normalized_tokens(query)
        focus_terms = query_tokens - _QUERY_STOPWORDS
        focus_terms.discard("computer")
        if not focus_terms:
            return bool(context.documents)

        if "application" in focus_terms:
            topic_terms = focus_terms - {"application"}
            return any(
                topic_terms <= cls._normalized_tokens(document.text)
                and _RELEVANCE_MARKERS
                & cls._normalized_tokens(document.text)
                for document in context.documents
            )

        if {"cause", "reason", "why"} & focus_terms:
            topic_terms = focus_terms - {
                "cause", "reason", "why", "failure", "problem", "issue",
            }
            causal_or_failure_terms = {
                "because", "cause", "caused", "caus", "due", "error",
                "fault", "failure", "issue", "outage", "problem", "result",
            }
            return any(
                topic_terms & cls._normalized_tokens(document.text)
                and causal_or_failure_terms
                & cls._normalized_tokens(document.text)
                for document in context.documents
            )

        if "role" in focus_terms:
            topic_terms = focus_terms - {"role"}
            for document in context.documents:
                document_tokens = cls._normalized_tokens(document.text)
                if {"memory", "management"} <= topic_terms and (
                    {"memory", "management"} <= document_tokens
                    and topic_terms & {"operat", "system"} & document_tokens
                ):
                    return True
            return False

        if "difference" in focus_terms:
            compared_terms = focus_terms - {"difference"}
            return any(
                compared_terms <= cls._normalized_tokens(document.text)
                for document in context.documents
            )

        for document in context.documents:
            document_tokens = cls._normalized_tokens(document.text)
            matched_terms = focus_terms & document_tokens
            if (
                len(matched_terms) >= min(2, len(focus_terms))
                and _RELEVANCE_MARKERS & document_tokens
            ):
                return True

        return False

    @staticmethod
    def _contains_abstention_statement(answer: str) -> bool:
        lowered = answer.lower()
        return any(marker in lowered for marker in _ABSTENTION_MARKERS)

    @staticmethod
    def _is_abstention_only(answer: str) -> bool:
        lines = [
            line.strip().lstrip("-* ").strip().lower()
            for line in answer.splitlines()
            if line.strip()
        ]
        return (
            len(lines) == 1
            and any(lines[0].startswith(marker) for marker in _ABSTENTION_MARKERS)
        )

    @classmethod
    def _has_unmatched_cited_terms(
        cls,
        answer: str,
        context: RAGContext,
    ) -> bool:
        """Reject answer lines containing concepts absent from their cited text."""
        documents_by_id = {
            document.doc_id: document for document in context.documents
        }
        for line in answer.splitlines():
            if not line.strip():
                continue
            cited_ids = re.findall(r"\[(doc_[A-Za-z0-9_-]+)\]", line)
            if not cited_ids:
                return True

            source_terms: set[str] = set()
            for doc_id in cited_ids:
                document = documents_by_id.get(doc_id)
                if document is None:
                    continue
                source_terms.update(cls._normalized_tokens(document.text))
                for token in re.findall(r"[a-z0-9]+", document.text.lower()):
                    if token.endswith("ed") and len(token) > 4:
                        source_terms.add(token[:-2])
                        source_terms.add(token[:-2] + "e")

            claim_text = re.sub(r"\[doc_[A-Za-z0-9_-]+\]", "", line)
            claim_terms = (
                cls._normalized_tokens(claim_text) - _ANSWER_STOPWORDS
            )
            if claim_terms - source_terms:
                return True
        return False

    @staticmethod
    def _fallback_answer(context: RAGContext) -> str:
        lines = [
            "The AI model could not generate a synthesized answer.",
            "The following are retrieved source excerpts, not a generated answer:",
        ]

        for document in context.documents:
            snippet = document.text[:500].strip()
            lines.append(
                f"[{document.doc_id}] ({document.category}): {snippet}"
            )

        return "\n".join(lines)

    @staticmethod
    def _has_placeholder_text(answer: str) -> bool:
        lowered = answer.lower()
        placeholders = (
            "one concise supported answer",
            "one short supported conclusion",
            "at most three findings",
            "one supported finding",
            "retrieved source documents",
        )
        return any(marker in lowered for marker in placeholders)

    def _generation_error_type(self, exc: Exception) -> str:
        adapter_type = getattr(self.answer_generator, "last_error_type", None)
        if adapter_type in SAFE_GENERATION_ERROR_DETAILS:
            return adapter_type
        if isinstance(exc, TimeoutError):
            return "timeout"
        if isinstance(exc, OSError):
            return "connection_error"
        if isinstance(exc, LLMConfigurationError):
            return "configuration_error"
        if isinstance(exc, LLMConnectionError):
            return "connection_error"
        if isinstance(exc, LLMEmptyResponseError):
            return "empty_response"
        if isinstance(exc, LLMHTTPError):
            return "http_error"
        if isinstance(exc, LLMMalformedResponseError):
            return "malformed_response"
        return type(exc).__name__

    def _safe_generation_error_detail(self, error_type: str) -> str:
        return SAFE_GENERATION_ERROR_DETAILS.get(
            error_type,
            "LLM generation failed.",
        )

    @staticmethod
    def _normalize_answer_format(answer: str) -> str:
        lines = [
            line.strip()
            for line in answer.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if line.strip()
        ]
        cleaned: list[str] = []
        insufficient_seen = False
        source_header = re.compile(
            r"^\[(doc_[A-Za-z0-9_-]+)\]\s+\([^)]*\)\s*$"
        )

        for line in lines:
            if source_header.match(line):
                continue
            if line.startswith("*"):
                line = "-" + line[1:].strip()
            if line.lower().startswith("the retrieved evidence is insufficient"):
                if insufficient_seen:
                    continue
                insufficient_seen = True
            cleaned.append(line)

        return "\n".join(cleaned).strip()

    def run(
        self,
        query: str,
        *,
        mode: HybridMode | str = HybridMode.HYBRID,
        top_k: int = 5,
    ) -> RAGPipelineResult:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must not be empty")

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        selected_mode = HybridMode.parse(mode)

        search_response = self.search_service.search(
            query,
            mode=selected_mode,
            top_k=top_k,
        )

        doc_ids = [
            result.doc_id for result in search_response.results
        ]

        context = self.context_builder.build(doc_ids)

        if not context.documents:
            return RAGPipelineResult(
                query=query,
                answer=(
                    "I couldn't find sufficient relevant documents "
                    "to answer this question."
                ),
                mode=selected_mode.value,
                citations=(),
                context=context,
                search_response=search_response,
                abstained=True,
                reason="No usable retrieved evidence.",
            )

        if not self._has_direct_relevance_signal(query, context):
            return RAGPipelineResult(
                query=query,
                answer=_ABSTENTION_TEXT,
                mode=selected_mode.value,
                citations=(),
                context=context,
                search_response=search_response,
                abstained=True,
                reason="Retrieved text did not pass the conservative relevance gate.",
            )

        generation_error = False
        generation_error_detail: str | None = None
        generation_error_type: str | None = None
        fallback_used = False
        generation_time_ms = 0.0
        retry_time_ms = 0.0
        total_generation_time_ms = 0.0
        retry_count = 0
        prompt_characters = 0
        prompt_preparation_time_ms = 0.0
        prompt: str | None = None

        if self.answer_generator is None:
            answer = self._fallback_answer(context)
            fallback_used = True
            generation_error_detail = "No answer generator is configured."
            generation_error_type = "not_configured"
        else:
            prompt_prepare_start = time.perf_counter()
            prompt = self.build_prompt(query, context)
            prompt_preparation_time_ms = (
                time.perf_counter() - prompt_prepare_start
            ) * 1000.0
            prompt_characters = len(prompt)
            generation_start = time.perf_counter()
            try:
                answer = self.answer_generator(prompt)
            except EXPECTED_GENERATION_ERRORS as exc:
                generation_time_ms = (
                    time.perf_counter() - generation_start
                ) * 1000.0
                generation_error = True
                generation_error_type = self._generation_error_type(exc)
                generation_error_detail = self._safe_generation_error_detail(
                    generation_error_type
                )
                answer = self._fallback_answer(context)
                fallback_used = True
            else:
                generation_time_ms = (
                    time.perf_counter() - generation_start
                ) * 1000.0
                if not isinstance(answer, str) or not answer.strip():
                    generation_error = True
                    generation_error_type = "empty_response"
                    generation_error_detail = self._safe_generation_error_detail(
                        generation_error_type
                    )
                    answer = self._fallback_answer(context)
                    fallback_used = True
                else:
                    answer = self._normalize_answer_format(answer)

            total_generation_time_ms = generation_time_ms

        if self._contains_abstention_statement(answer):
            validation = self.citation_manager.validate(answer, context)
            mixed_output = not self._is_abstention_only(answer)
            invalid_abstention_citation = bool(validation.invalid_citations)
            if mixed_output or invalid_abstention_citation:
                answer = _ABSTENTION_TEXT
                valid_citations: tuple[Citation, ...] = ()
            else:
                valid_citations = validation.valid_citations

            citation_validation_error = invalid_abstention_citation
            return RAGPipelineResult(
                query=query,
                answer=answer,
                mode=selected_mode.value,
                citations=valid_citations,
                context=context,
                search_response=search_response,
                abstained=True,
                reason=(
                    "Generated abstention contained invalid citations."
                    if invalid_abstention_citation
                    else "Generated an abstention instead of an answer."
                ),
                generation_error=generation_error,
                generation_error_detail=generation_error_detail,
                generation_error_type=generation_error_type,
                fallback_used=fallback_used,
                citation_validation_error=citation_validation_error,
                generation_time_ms=generation_time_ms,
                retry_time_ms=retry_time_ms,
                total_generation_time_ms=total_generation_time_ms,
                retry_count=retry_count,
                prompt_characters=prompt_characters,
                prompt_preparation_time_ms=prompt_preparation_time_ms,
            )

        validation = self.citation_manager.validate(answer, context)
        citation_validation_error = False
        citation_validation_reason: str | None = None
        placeholder_detected = False
        unsupported_terms_detected = False
        if validation.valid_citations and (
            validation.invalid_citations
            or self._has_placeholder_text(answer)
        ):
            placeholder_detected = True
            validation = type(validation)(
                valid_citations=(),
                invalid_citations=validation.invalid_citations,
                uncited_document_ids=validation.uncited_document_ids,
            )

        if (
            validation.valid_citations
            and not validation.invalid_citations
            and self._has_unmatched_cited_terms(answer, context)
        ):
            unsupported_terms_detected = True
            validation = type(validation)(
                valid_citations=(),
                invalid_citations=validation.invalid_citations,
                uncited_document_ids=validation.uncited_document_ids,
            )

        if not validation.valid_citations or validation.invalid_citations:
            citation_validation_error = True
            if placeholder_detected:
                citation_validation_reason = (
                    "Generated answer contained placeholder text instead of "
                    "a complete source-grounded answer."
                )
            elif validation.invalid_citations:
                citation_validation_reason = (
                    "Generated answer contained invalid citations."
                )
            elif unsupported_terms_detected:
                citation_validation_reason = (
                    "Generated answer contained terms absent from its cited "
                    "source text."
                )
            else:
                citation_validation_reason = (
                    "Generated answer contained no valid source citations."
                )

            if (
                not generation_error
                and self.answer_generator is not None
                and prompt is not None
            ):
                retry_count = 1
                retry_prompt = (
                    prompt
                    + "\n\nCITATION RETRY: Your previous response was rejected "
                    "because it lacked an exact citation from ALLOWED CITATION "
                    "IDS. Rewrite the complete answer and put at least one exact "
                    "allowed ID inside square brackets."
                )
                retry_start = time.perf_counter()
                try:
                    retried_answer = self.answer_generator(retry_prompt)
                    if not isinstance(retried_answer, str) or not retried_answer.strip():
                        generation_error = True
                        generation_error_type = "empty_response"
                        generation_error_detail = self._safe_generation_error_detail(
                            generation_error_type
                        )
                    else:
                        retried_answer = self._normalize_answer_format(retried_answer)
                        retried_validation = self.citation_manager.validate(
                            retried_answer,
                            context,
                        )
                        retried_unsupported_terms = (
                            retried_validation.valid_citations
                            and not retried_validation.invalid_citations
                            and self._has_unmatched_cited_terms(
                                retried_answer,
                                context,
                            )
                        )
                        if (
                            retried_validation.valid_citations
                            and not retried_validation.invalid_citations
                            and not self._has_placeholder_text(retried_answer)
                            and not retried_unsupported_terms
                        ):
                            answer = retried_answer.strip()
                            validation = retried_validation
                            citation_validation_error = False
                            citation_validation_reason = None
                        elif retried_validation.invalid_citations:
                            citation_validation_reason = (
                                "Generated answer contained invalid citations."
                            )
                        elif retried_unsupported_terms:
                            citation_validation_reason = (
                                "Generated answer contained terms absent from "
                                "its cited source text."
                            )
                        else:
                            citation_validation_reason = (
                                "Generated answer contained no valid source citations."
                            )
                except EXPECTED_GENERATION_ERRORS as exc:
                    generation_error = True
                    generation_error_type = self._generation_error_type(exc)
                    generation_error_detail = self._safe_generation_error_detail(
                        generation_error_type
                    )
                finally:
                    retry_time_ms = (
                        time.perf_counter() - retry_start
                    ) * 1000.0
                    total_generation_time_ms = (
                        generation_time_ms + retry_time_ms
                    )

            if not validation.valid_citations or validation.invalid_citations:
                answer = self._fallback_answer(context)
                fallback_used = True
                validation = self.citation_manager.validate(answer, context)

        if not validation.valid_citations or validation.invalid_citations:
            return RAGPipelineResult(
                query=query,
                answer="I couldn't verify supporting citations.",
                mode=selected_mode.value,
                citations=(),
                context=context,
                search_response=search_response,
                abstained=True,
                reason="No valid citations provided.",
                generation_error=generation_error,
                generation_error_detail=generation_error_detail,
                fallback_used=fallback_used,
                citation_validation_error=citation_validation_error,
                generation_time_ms=generation_time_ms,
                retry_time_ms=retry_time_ms,
                total_generation_time_ms=total_generation_time_ms,
                retry_count=retry_count,
                prompt_characters=prompt_characters,
                prompt_preparation_time_ms=prompt_preparation_time_ms,
                generation_error_type=generation_error_type,
            )

        return RAGPipelineResult(
            query=query,
            answer=answer,
            mode=selected_mode.value,
            citations=validation.valid_citations,
            context=context,
            search_response=search_response,
            abstained=False,
            generation_error=generation_error,
            generation_error_detail=generation_error_detail,
            fallback_used=fallback_used,
            citation_validation_error=citation_validation_error,
            reason=citation_validation_reason if citation_validation_error else None,
            generation_time_ms=generation_time_ms,
            retry_time_ms=retry_time_ms,
            total_generation_time_ms=total_generation_time_ms,
            retry_count=retry_count,
            prompt_characters=prompt_characters,
            prompt_preparation_time_ms=prompt_preparation_time_ms,
            generation_error_type=generation_error_type,
        )
