"""Unit tests for src.preprocessing.pipeline and raw dataset integrity."""

import csv
from pathlib import Path

from src.preprocessing.pipeline import (
    PreprocessingConfig,
    PreprocessingResult,
    preprocess_text,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_pipeline_returns_distinct_variants() -> None:
    raw = "The Cars are RUNNING fast! Visit https://example.com or mail dev@test.org."
    result = preprocess_text(raw)

    assert isinstance(result, PreprocessingResult)
    assert result.normalized_text == "the cars are running fast visit or mail"
    assert result.tokens == [
        "the",
        "cars",
        "are",
        "running",
        "fast",
        "visit",
        "or",
        "mail",
    ]
    assert result.filtered_tokens == ["cars", "running", "fast", "visit", "mail"]
    assert result.stemmed_tokens == ["car", "run", "fast", "visit", "mail"]
    assert result.lemmatized_tokens == ["car", "running", "fast", "visit", "mail"]

    # Ensure variants are distinct list objects and do not overwrite one another
    assert result.tokens is not result.filtered_tokens
    assert result.filtered_tokens is not result.stemmed_tokens
    assert result.filtered_tokens is not result.lemmatized_tokens


def test_pipeline_configurable_options() -> None:
    raw = "The Cars are running"
    cfg = PreprocessingConfig(
        remove_stopwords=False,
        apply_stemming=False,
        lemmatizer_pos="v",
    )
    result = preprocess_text(raw, config=cfg)

    assert result.tokens == ["the", "cars", "are", "running"]
    assert result.filtered_tokens == ["the", "cars", "are", "running"]
    assert result.stemmed_tokens == []
    assert result.lemmatized_tokens == ["the", "cars", "be", "run"]


def test_pipeline_handles_empty_and_none() -> None:
    for bad_input in ("", "   \n\t ", None):
        result = preprocess_text(bad_input)
        assert result.normalized_text == ""
        assert result.tokens == []
        assert result.filtered_tokens == []
        assert result.stemmed_tokens == []
        assert result.lemmatized_tokens == []


def test_raw_dataset_integrity() -> None:
    documents_dir = PROJECT_ROOT / "dataset" / "documents"
    metadata_path = PROJECT_ROOT / "dataset" / "metadata.csv"

    assert documents_dir.is_dir()
    assert metadata_path.is_file()

    txt_files = list(documents_dir.glob("*.txt"))
    assert len(txt_files) == 1000

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 1000
    for row in rows:
        doc_path = documents_dir / row["filename"]
        assert doc_path.is_file()
        assert doc_path.read_text(encoding="utf-8").strip() != ""
