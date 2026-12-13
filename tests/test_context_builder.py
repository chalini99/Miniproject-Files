
"""Tests for bounded RAG context construction."""

import json

import pytest

from src.rag.context_builder import (
    ContextBuilder,
    DocumentStore,
)


@pytest.fixture
def document_store(tmp_path):
    """Create a temporary processed-document dataset."""
    dataset_path = tmp_path / "documents.jsonl"

    documents = [
        {
            "doc_id": "doc_00001",
            "category": "science",
            "normalized_text": "Science document content. " * 100,
        },
        {
            "doc_id": "doc_00002",
            "category": "technology",
            "normalized_text": "Technology document content. " * 100,
        },
        {
            "doc_id": "doc_00003",
            "category": "education",
            "normalized_text": "Education document content.",
        },
    ]

    with dataset_path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document) + "\n")

    return DocumentStore(dataset_path)


def test_loads_retrieved_documents(document_store):
    builder = ContextBuilder(document_store)

    result = builder.build(["doc_00001", "doc_00002"])

    assert len(result.documents) == 2
    assert result.documents[0].doc_id == "doc_00001"
    assert result.documents[1].doc_id == "doc_00002"


def test_removes_duplicate_document_ids(document_store):
    builder = ContextBuilder(document_store)

    result = builder.build(
        ["doc_00001", "doc_00001", "doc_00002"]
    )

    assert len(result.documents) == 2
    assert [doc.doc_id for doc in result.documents] == [
        "doc_00001",
        "doc_00002",
    ]


def test_reports_missing_document_ids(document_store):
    builder = ContextBuilder(document_store)

    result = builder.build(
        ["doc_00001", "doc_99999"]
    )

    assert result.missing_ids == ("doc_99999",)


def test_distributes_context_across_documents(document_store):
    builder = ContextBuilder(
        document_store,
        max_context_chars=1000,
    )

    result = builder.build(
        ["doc_00001", "doc_00002"]
    )

    assert len(result.documents) == 2

    first_length = len(result.documents[0].text)
    second_length = len(result.documents[1].text)

    assert first_length > 0
    assert second_length > 0
    assert abs(first_length - second_length) <= 5


def test_context_never_exceeds_character_limit(document_store):
    limit = 1000
    builder = ContextBuilder(
        document_store,
        max_context_chars=limit,
    )

    result = builder.build(
        ["doc_00001", "doc_00002", "doc_00003"]
    )

    assert len(result.text) <= limit
    assert result.total_characters == len(result.text)


def test_separator_is_included_in_character_count(document_store):
    builder = ContextBuilder(
        document_store,
        max_context_chars=1000,
    )

    result = builder.build(
        ["doc_00001", "doc_00002"]
    )

    assert "--- SOURCE DOCUMENT ---" in result.text
    assert result.total_characters == len(result.text)


def test_empty_retrieval_returns_empty_context(document_store):
    builder = ContextBuilder(document_store)

    result = builder.build([])

    assert result.text == ""
    assert result.documents == ()
    assert result.missing_ids == ()
    assert result.total_characters == 0


def test_invalid_context_limit_is_rejected(document_store):
    with pytest.raises(ValueError):
        ContextBuilder(document_store, max_context_chars=0)

    with pytest.raises(ValueError):
        ContextBuilder(document_store, max_context_chars=-1)


def test_missing_ids_are_checked_even_after_long_documents(
    document_store,
):
    builder = ContextBuilder(
        document_store,
        max_context_chars=500,
    )

    result = builder.build(
        ["doc_00001", "doc_99999", "doc_00002"]
    )

    assert result.missing_ids == ("doc_99999",)
