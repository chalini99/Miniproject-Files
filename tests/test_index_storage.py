"""Unit tests for src.indexing.index_storage."""

import json
from pathlib import Path

import pytest

from src.indexing.index_storage import (
    IndexStorageError,
    compare_indexes,
    load_index,
    save_index,
)
from src.indexing.inverted_index import InvertedIndex


def _sample_index() -> InvertedIndex:
    index = InvertedIndex()
    index.add_document("doc_00001", ["hash", "map", "hash"], category="cs.dsa")
    index.add_document("doc_00002", ["inverted", "index", "map"], category="cs.ir")
    index.add_document("doc_00003", [], category="misc")
    return index


def test_save_and_load_preserves_integrity(tmp_path: Path) -> None:
    original = _sample_index()
    target = tmp_path / "inverted_index.json"

    size_bytes = save_index(original, target)
    assert size_bytes > 0
    assert target.is_file()

    reloaded = load_index(target)
    equivalent, diffs = compare_indexes(original, reloaded)
    assert equivalent is True, diffs
    assert reloaded.get_term_frequency("hash", "doc_00001") == 2
    assert reloaded.get_document_frequency("map") == 2
    rec3 = reloaded.get_document_record("doc_00003")
    assert rec3 is not None and rec3.category == "misc" and rec3.length == 0


def test_overwrite_protection(tmp_path: Path) -> None:
    index = _sample_index()
    target = tmp_path / "inverted_index.json"
    save_index(index, target)

    with pytest.raises(FileExistsError):
        save_index(index, target, force=False)

    # Explicit force=True permits overwrite
    new_size = save_index(index, target, force=True)
    assert new_size > 0


def test_load_missing_or_corrupted_index(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "missing.json")

    corrupt_json = tmp_path / "corrupt.json"
    corrupt_json.write_text("{bad json", encoding="utf-8")
    with pytest.raises(IndexStorageError, match="Failed to parse"):
        load_index(corrupt_json)

    wrong_version = tmp_path / "wrong_version.json"
    wrong_version.write_text(
        json.dumps({"format_version": "99.0", "documents": [], "terms": {}}),
        encoding="utf-8",
    )
    with pytest.raises(IndexStorageError, match="format_version"):
        load_index(wrong_version)

    df_mismatch = tmp_path / "df_mismatch.json"
    df_mismatch.write_text(
        json.dumps(
            {
                "format_version": "1.0",
                "documents": [
                    {
                        "doc_id": "doc_1",
                        "category": "cat",
                        "length": 1,
                        "unique_term_count": 1,
                    }
                ],
                "terms": {
                    "alpha": {
                        "document_frequency": 2,
                        "postings": [{"doc_id": "doc_1", "term_frequency": 1}],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(IndexStorageError, match="Document frequency mismatch"):
        load_index(df_mismatch)
