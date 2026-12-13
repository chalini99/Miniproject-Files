"""Unit tests for src.indexing.index_builder."""

import json
from pathlib import Path

import pytest

from src.indexing.index_builder import IndexBuildError, build_index_from_jsonl
from src.indexing.inverted_index import Posting


def test_build_index_from_jsonl_valid_records(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "processed.jsonl"
    records = [
        {
            "doc_id": "doc_00001",
            "category": "sci.space",
            "filtered_tokens": ["orbit", "satellite", "orbit"],
        },
        {
            "doc_id": "doc_00002",
            "category": "comp.graphics",
            "filtered_tokens": ["pixel", "shader", "orbit"],
        },
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(item) for item in records) + "\n",
        encoding="utf-8",
    )

    progress_calls: list[int] = []
    summary = build_index_from_jsonl(
        jsonl_path,
        progress_interval=1,
        progress_callback=progress_calls.append,
    )

    assert summary.documents_processed == 2
    assert summary.categories_count == 2
    assert summary.vocabulary_size == 4
    assert summary.total_postings == 5
    assert progress_calls == [1, 2]

    doc1 = summary.index.get_document_record("doc_00001")
    doc2 = summary.index.get_document_record("doc_00002")
    assert doc1 is not None and doc1.category == "sci.space"
    assert doc2 is not None and doc2.category == "comp.graphics"
    assert summary.index.get_postings("orbit") == [
        Posting(doc_id="doc_00001", term_frequency=2),
        Posting(doc_id="doc_00002", term_frequency=1),
    ]


def test_build_index_rejects_malformed_and_invalid_records(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(IndexBuildError, match="Malformed JSON"):
        build_index_from_jsonl(bad_json)

    missing_field = tmp_path / "missing.jsonl"
    missing_field.write_text(
        json.dumps({"doc_id": "doc_1", "category": "cat"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(IndexBuildError, match="Missing required field"):
        build_index_from_jsonl(missing_field)

    dup_id = tmp_path / "dup.jsonl"
    row = json.dumps(
        {"doc_id": "doc_1", "category": "cat", "filtered_tokens": ["a"]}
    )
    dup_id.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(IndexBuildError, match="Duplicate doc_id"):
        build_index_from_jsonl(dup_id)


def test_build_index_empty_or_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_index_from_jsonl(tmp_path / "nonexistent.jsonl")

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(IndexBuildError, match="No document records found"):
        build_index_from_jsonl(empty_file)
