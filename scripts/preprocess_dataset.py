"""Phase 2: Preprocess all 1,000 documents into structured UTF-8 JSONL.

Usage:
    python scripts/preprocess_dataset.py
    python scripts/preprocess_dataset.py --force
    python scripts/preprocess_dataset.py --validate-only
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    MissingNLTKResourceError,
    PreprocessingConfig,
    preprocess_text,
    verify_wordnet_resources,
)

EXPECTED_DOCUMENT_COUNT = 1000
REQUIRED_FIELDS: tuple[str, ...] = (
    "doc_id",
    "category",
    "normalized_text",
    "tokens",
    "filtered_tokens",
    "stemmed_tokens",
    "lemmatized_tokens",
)
TOKEN_FIELDS: tuple[str, ...] = (
    "tokens",
    "filtered_tokens",
    "stemmed_tokens",
    "lemmatized_tokens",
)


def get_paths() -> tuple[Path, Path, Path, Path]:
    """Return (documents_dir, metadata_path, processed_dir, output_jsonl_path)."""
    dataset_dir = PROJECT_ROOT / "dataset"
    documents_dir = dataset_dir / "documents"
    metadata_path = dataset_dir / "metadata.csv"
    processed_dir = dataset_dir / "processed"
    output_jsonl_path = processed_dir / "processed_documents.jsonl"
    return documents_dir, metadata_path, processed_dir, output_jsonl_path


def load_metadata(metadata_path: Path) -> list[dict[str, str]]:
    """Load dataset/metadata.csv in deterministic row order."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if len(rows) != EXPECTED_DOCUMENT_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENT_COUNT} metadata rows, found {len(rows)}."
        )
    return rows


def check_existing_output(output_jsonl_path: Path, force: bool) -> None:
    """Prevent accidental overwrite of processed JSONL output unless --force is set."""
    if output_jsonl_path.exists() and not force:
        print(
            f"[ABORTED] Processed output already exists at {output_jsonl_path}.\n"
            "To avoid overwriting existing data, no files were modified.\n"
            "Re-run with --force to regenerate, or --validate-only to check it.",
            file=sys.stderr,
        )
        sys.exit(1)


def process_dataset(
    documents_dir: Path,
    metadata_rows: list[dict[str, str]],
    output_jsonl_path: Path,
) -> tuple[int, list[dict[str, str]]]:
    """Process all documents referenced by metadata.csv and write JSONL output."""
    verify_wordnet_resources()
    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    config = PreprocessingConfig()
    failures: list[dict[str, str]] = []
    written_count = 0

    print(f"Processing {len(metadata_rows)} documents from {documents_dir}...")

    with output_jsonl_path.open("w", encoding="utf-8", newline="\n") as out_file:
        for idx, row in enumerate(metadata_rows, start=1):
            doc_id = row["doc_id"]
            category = row["category"]
            filename = row["filename"]
            doc_path = documents_dir / filename

            try:
                raw_text = doc_path.read_text(encoding="utf-8")
                result = preprocess_text(raw_text, config=config)
                record = {
                    "doc_id": doc_id,
                    "category": category,
                    "normalized_text": result.normalized_text,
                    "tokens": result.tokens,
                    "filtered_tokens": result.filtered_tokens,
                    "stemmed_tokens": result.stemmed_tokens,
                    "lemmatized_tokens": result.lemmatized_tokens,
                }
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                written_count += 1
            except Exception as exc:  # noqa: BLE001 - explicitly record and report failures
                failures.append(
                    {
                        "doc_id": doc_id,
                        "filename": filename,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

            if idx % 200 == 0 or idx == len(metadata_rows):
                print(f"  Processed {idx}/{len(metadata_rows)} documents...")

    print(f"Saved {written_count} JSONL record(s) to {output_jsonl_path}.")
    if failures:
        print(f"[WARNING] {len(failures)} document(s) failed during preprocessing:")
        for failure in failures:
            print(
                f"  - {failure['doc_id']} ({failure['filename']}): {failure['error']}"
            )
    return written_count, failures


def validate_processed_dataset(
    documents_dir: Path,
    metadata_rows: list[dict[str, str]],
    output_jsonl_path: Path,
) -> bool:
    """Validate processed JSONL output and verify raw documents remain intact."""
    print("\n=== Phase 2 Dataset Preprocessing Validation Report ===")

    if not output_jsonl_path.is_file():
        print(f"[FAIL] Processed JSONL file not found: {output_jsonl_path}")
        return False

    expected_by_id = {row["doc_id"]: row["category"] for row in metadata_rows}
    expected_filenames = {row["filename"] for row in metadata_rows}

    raw_txt_files = sorted(documents_dir.glob("*.txt")) if documents_dir.exists() else []
    raw_filenames = {path.name for path in raw_txt_files}
    raw_missing = sorted(expected_filenames - raw_filenames)
    raw_extra = sorted(raw_filenames - expected_filenames)
    raw_empty = 0
    for path in raw_txt_files:
        content = path.read_text(encoding="utf-8")
        if not content.strip():
            raw_empty += 1

    records: list[dict[str, object]] = []
    malformed_lines: list[tuple[int, str]] = []

    with output_jsonl_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                malformed_lines.append((line_num, "Empty JSONL line"))
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                malformed_lines.append((line_num, f"JSONDecodeError: {exc}"))
                continue
            if not isinstance(parsed, dict):
                malformed_lines.append((line_num, "JSON record is not an object"))
                continue
            records.append(parsed)

    seen_ids: Counter[str] = Counter()
    missing_fields_count = 0
    category_mismatches: list[str] = []
    invalid_token_fields: list[str] = []
    empty_output_counts: Counter[str] = Counter()

    for record in records:
        missing = [field for field in REQUIRED_FIELDS if field not in record]
        if missing:
            missing_fields_count += 1
            continue

        doc_id = str(record["doc_id"])
        category = str(record["category"])
        seen_ids[doc_id] += 1

        if expected_by_id.get(doc_id) != category:
            category_mismatches.append(doc_id)

        norm_text = record["normalized_text"]
        if not isinstance(norm_text, str):
            invalid_token_fields.append(f"{doc_id}.normalized_text")
        elif not norm_text:
            empty_output_counts["normalized_text"] += 1

        for field in TOKEN_FIELDS:
            value = record[field]
            if not isinstance(value, list) or not all(
                isinstance(item, str) for item in value
            ):
                invalid_token_fields.append(f"{doc_id}.{field}")
            elif len(value) == 0:
                empty_output_counts[field] += 1

    duplicate_ids = [doc_id for doc_id, count in seen_ids.items() if count != 1]
    missing_ids = sorted(set(expected_by_id) - set(seen_ids))
    extra_ids = sorted(set(seen_ids) - set(expected_by_id))

    checks = [
        (
            "Exactly 1,000 output records exist",
            len(records) == EXPECTED_DOCUMENT_COUNT,
            f"found {len(records)}",
        ),
        (
            "Every original doc_id appears exactly once",
            not duplicate_ids and not missing_ids and not extra_ids,
            f"duplicates={len(duplicate_ids)}, missing={len(missing_ids)}, extra={len(extra_ids)}",
        ),
        (
            "Every category matches metadata.csv",
            len(category_mismatches) == 0 and len(records) == EXPECTED_DOCUMENT_COUNT,
            f"mismatches={len(category_mismatches)}",
        ),
        (
            "No required output field is missing",
            missing_fields_count == 0,
            f"records_with_missing_fields={missing_fields_count}",
        ),
        (
            "No malformed JSONL records exist",
            len(malformed_lines) == 0,
            f"malformed={len(malformed_lines)}",
        ),
        (
            "All token fields contain valid lists of strings",
            len(invalid_token_fields) == 0,
            f"invalid_fields={len(invalid_token_fields)}",
        ),
        (
            "Raw document count and original files remain unchanged",
            len(raw_txt_files) == EXPECTED_DOCUMENT_COUNT
            and not raw_missing
            and not raw_extra
            and raw_empty == 0,
            f"raw_files={len(raw_txt_files)}, missing={len(raw_missing)}, extra={len(raw_extra)}, empty={raw_empty}",
        ),
    ]

    all_passed = True
    for label, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"[{status}] {label} ({detail})")

    print("\nEmpty output field counts:")
    for field in ("normalized_text", *TOKEN_FIELDS):
        print(f"  - {field}: {empty_output_counts[field]}")

    if malformed_lines:
        print("\nMalformed JSONL lines:")
        for line_num, reason in malformed_lines[:10]:
            print(f"  - Line {line_num}: {reason}")

    overall = "PASSED" if all_passed else "FAILED"
    print(f"\nOverall Validation Status: {overall}")
    return all_passed


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess the 1,000 raw Phase 1 documents into dataset/processed/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing processed JSONL output.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip preprocessing and validate existing JSONL output only.",
    )
    return parser.parse_args()


def main() -> int:
    """Run Phase 2 dataset preprocessing and validation."""
    args = parse_args()
    documents_dir, metadata_path, _, output_jsonl_path = get_paths()

    try:
        metadata_rows = load_metadata(metadata_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.validate_only:
        ok = validate_processed_dataset(
            documents_dir, metadata_rows, output_jsonl_path
        )
        return 0 if ok else 1

    check_existing_output(output_jsonl_path, force=args.force)

    try:
        _, failures = process_dataset(documents_dir, metadata_rows, output_jsonl_path)
    except MissingNLTKResourceError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    valid = validate_processed_dataset(
        documents_dir, metadata_rows, output_jsonl_path
    )
    return 0 if (valid and not failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
