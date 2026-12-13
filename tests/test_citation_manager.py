
"""Tests for RAG citation extraction and validation."""

import pytest

from src.rag.citation_manager import CitationManager
from src.rag.context_builder import ContextDocument, RAGContext


@pytest.fixture
def rag_context():
    documents = (
        ContextDocument(
            doc_id="doc_00001",
            category="science",
            text="Scientific research and experimental findings.",
        ),
        ContextDocument(
            doc_id="doc_00002",
            category="technology",
            text="Technology advances in artificial intelligence.",
        ),
    )

    return RAGContext(
        text="Retrieved source documents.",
        documents=documents,
        missing_ids=(),
        total_characters=30,
    )


@pytest.fixture
def manager():
    return CitationManager(snippet_chars=20)


def test_extracts_citation_ids(manager):
    answer = "Research supports this [doc_00001]."

    assert manager.extract(answer) == ("doc_00001",)


def test_extracts_multiple_unique_citations(manager):
    answer = (
        "First [doc_00001], second [doc_00002], "
        "again [doc_00001]."
    )

    assert manager.extract(answer) == (
        "doc_00001",
        "doc_00002",
    )


def test_validates_retrieved_citations(manager, rag_context):
    answer = "Research supports this [doc_00001]."

    result = manager.validate(answer, rag_context)

    assert len(result.valid_citations) == 1
    assert result.valid_citations[0].doc_id == "doc_00001"
    assert result.invalid_citations == ()
    assert result.is_valid is True


def test_rejects_fabricated_citations(manager, rag_context):
    answer = "This source proves it [doc_99999]."

    result = manager.validate(answer, rag_context)

    assert result.valid_citations == ()
    assert result.invalid_citations == ("doc_99999",)
    assert result.is_valid is False


def test_rejects_existing_but_unretrieved_document(
    manager,
    rag_context,
):
    answer = "Additional evidence [doc_00003]."

    result = manager.validate(answer, rag_context)

    assert result.invalid_citations == ("doc_00003",)
    assert result.is_valid is False


def test_rejects_non_document_bracket_references(manager, rag_context):
    answer = "Evidence is described by [tamminen et al, 1984] [doc_00001]."

    result = manager.validate(answer, rag_context)

    assert [citation.doc_id for citation in result.valid_citations] == ["doc_00001"]
    assert result.invalid_citations == ("tamminen et al, 1984",)
    assert result.is_valid is False


def test_reports_uncited_documents(manager, rag_context):
    answer = "Only one source is used [doc_00001]."

    result = manager.validate(answer, rag_context)

    assert result.uncited_document_ids == ("doc_00002",)


def test_returns_correct_source_metadata(manager, rag_context):
    answer = "Evidence [doc_00002]."

    result = manager.validate(answer, rag_context)

    citation = result.valid_citations[0]

    assert citation.doc_id == "doc_00002"
    assert citation.category == "technology"
    assert citation.rank == 2
    assert citation.snippet == (
        "Technology advances "
    )


def test_empty_answer_has_no_citations(manager, rag_context):
    result = manager.validate("", rag_context)

    assert result.valid_citations == ()
    assert result.invalid_citations == ()
    assert result.uncited_document_ids == (
        "doc_00001",
        "doc_00002",
    )
    assert result.is_valid is True


def test_rejects_non_string_answer(manager):
    with pytest.raises(TypeError):
        manager.extract(None)


def test_rejects_invalid_snippet_length():
    with pytest.raises(ValueError):
        CitationManager(snippet_chars=0)

    with pytest.raises(ValueError):
        CitationManager(snippet_chars=-1)
