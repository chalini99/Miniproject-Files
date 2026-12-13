
"""Extract and validate citations against retrieved RAG documents."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.rag.context_builder import ContextDocument, RAGContext

CITATION_PATTERN = re.compile(r"\[(doc_[A-Za-z0-9_-]+)\]")
BRACKET_REFERENCE_PATTERN = re.compile(r"\[([A-Za-z0-9][^\[\]]*)\]")


@dataclass(frozen=True)
class Citation:
    """A validated reference to a retrieved document."""

    doc_id: str
    category: str
    snippet: str
    rank: int


@dataclass(frozen=True)
class CitationValidationResult:
    """Result of validating citations in a generated answer."""

    valid_citations: tuple[Citation, ...]
    invalid_citations: tuple[str, ...]
    uncited_document_ids: tuple[str, ...]

    @property
    def is_valid(self) -> bool:
        return not self.invalid_citations


class CitationManager:
    """Validate generated citations against the supplied RAG context."""

    def __init__(self, snippet_chars: int = 240) -> None:
        if snippet_chars <= 0:
            raise ValueError("snippet_chars must be positive")

        self.snippet_chars = snippet_chars

    def extract(self, answer: str) -> tuple[str, ...]:
        """Extract unique citation IDs in order of appearance."""
        if not isinstance(answer, str):
            raise TypeError("answer must be a string")

        return tuple(dict.fromkeys(CITATION_PATTERN.findall(answer)))

    def extract_references(self, answer: str) -> tuple[str, ...]:
        """Extract bracketed references, including malformed or invented ones."""
        if not isinstance(answer, str):
            raise TypeError("answer must be a string")
        return tuple(
            dict.fromkeys(BRACKET_REFERENCE_PATTERN.findall(answer))
        )

    def validate(
        self,
        answer: str,
        context: RAGContext,
    ) -> CitationValidationResult:
        """Validate citations and attach retrieved-source metadata."""
        extracted_references = self.extract_references(answer)

        documents_by_id: dict[str, tuple[int, ContextDocument]] = {
            document.doc_id: (rank, document)
            for rank, document in enumerate(context.documents, start=1)
        }

        valid: list[Citation] = []
        invalid: list[str] = []

        for reference in extracted_references:
            if not reference.startswith("doc_"):
                invalid.append(reference)
                continue

            retrieved = documents_by_id.get(reference)

            if retrieved is None:
                invalid.append(reference)
                continue

            rank, document = retrieved

            valid.append(
                Citation(
                    doc_id=document.doc_id,
                    category=document.category,
                    snippet=document.text[: self.snippet_chars],
                    rank=rank,
                )
            )

        cited_ids = {citation.doc_id for citation in valid}

        uncited = tuple(
            document.doc_id
            for document in context.documents
            if document.doc_id not in cited_ids
        )

        return CitationValidationResult(
            valid_citations=tuple(valid),
            invalid_citations=tuple(invalid),
            uncited_document_ids=uncited,
        )
