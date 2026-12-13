"""Phase 1: Acquire and prepare a deterministic 1,000-document subset of 20 Newsgroups.

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --force
    python scripts/download_dataset.py --validate-only
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from sklearn.datasets import fetch_20newsgroups

SEED = 42
DOCS_PER_CATEGORY = 50
EXPECTED_CATEGORIES = 20
EXPECTED_TOTAL_DOCS = EXPECTED_CATEGORIES * DOCS_PER_CATEGORY


@dataclass(frozen=True)
class DocumentRecord:
    """Metadata and raw text for a single sampled document."""

    doc_id: str
    category: str
    filename: str
    source_index: int
    text: str


def get_project_paths() -> tuple[Path, Path, Path]:
    """Return (project_root, documents_dir, metadata_path) using pathlib for Windows safety."""
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "dataset"
    documents_dir = dataset_dir / "documents"
    metadata_path = dataset_dir / "metadata.csv"
    return project_root, documents_dir, metadata_path


def check_existing_data(documents_dir: Path, metadata_path: Path, force: bool) -> None:
    """Abort if downloaded dataset artifacts already exist unless --force is specified."""
    existing_txt = list(documents_dir.glob("*.txt")) if documents_dir.exists() else []
    has_metadata = metadata_path.exists()

    if (existing_txt or has_metadata) and not force:
        details: list[str] = []
        if existing_txt:
            details.append(f"{len(existing_txt)} .txt file(s) in {documents_dir}")
        if has_metadata:
            details.append(f"metadata file at {metadata_path}")
        joined = " and ".join(details)
        print(
            f"[ABORTED] Existing dataset data detected ({joined}).\n"
            "To prevent silently overwriting existing data, no files were modified.\n"
            "Re-run with --force to replace existing files, or --validate-only to check them.",
            file=sys.stderr,
        )
        sys.exit(1)


def sample_20newsgroups(
    seed: int = SEED,
    docs_per_category: int = DOCS_PER_CATEGORY,
) -> tuple[list[DocumentRecord], dict[str, int]]:
    """Fetch 20 Newsgroups (subset='all') and deterministically sample per category."""
    print("Downloading / loading 20 Newsgroups dataset (subset='all', original text preserved)...")
    dataset = fetch_20newsgroups(subset="all", remove=())

    target_names: list[str] = list(dataset.target_names)
    if len(target_names) != EXPECTED_CATEGORIES:
        raise ValueError(
            f"Expected {EXPECTED_CATEGORIES} categories, got {len(target_names)}."
        )

    rng = random.Random(seed)
    records: list[DocumentRecord] = []
    skipped_empty: dict[str, int] = {}
    doc_counter = 1

    print(
        f"Loaded {len(dataset.data)} total source documents across "
        f"{len(target_names)} categories."
    )
    print(f"Sampling {docs_per_category} documents per category (seed={seed})...")

    for cat_idx, category_name in enumerate(target_names):
        candidate_indices: list[int] = []
        empty_count = 0

        for src_idx, target_idx in enumerate(dataset.target):
            if int(target_idx) != cat_idx:
                continue
            text = dataset.data[src_idx]
            if not text or not text.strip():
                empty_count += 1
                continue
            candidate_indices.append(src_idx)

        if empty_count > 0:
            skipped_empty[category_name] = empty_count

        if len(candidate_indices) < docs_per_category:
            raise ValueError(
                f"Category '{category_name}' only has {len(candidate_indices)} non-empty "
                f"documents, fewer than required {docs_per_category}."
            )

        selected_indices = rng.sample(candidate_indices, docs_per_category)

        for src_idx in selected_indices:
            doc_id = f"doc_{doc_counter:05d}"
            filename = f"{doc_id}.txt"
            records.append(
                DocumentRecord(
                    doc_id=doc_id,
                    category=category_name,
                    filename=filename,
                    source_index=src_idx,
                    text=dataset.data[src_idx],
                )
            )
            doc_counter += 1

    return records, skipped_empty


def save_dataset(
    records: list[DocumentRecord],
    documents_dir: Path,
    metadata_path: Path,
    force: bool,
) -> None:
    """Write sampled UTF-8 text documents and metadata.csv."""
    documents_dir.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    if force:
        for old_file in documents_dir.glob("*.txt"):
            old_file.unlink()
        if metadata_path.exists():
            metadata_path.unlink()

    print(f"Writing {len(records)} UTF-8 text files to {documents_dir}...")
    for record in records:
        doc_path = documents_dir / record.filename
        doc_path.write_text(record.text, encoding="utf-8", newline="\n")

    print(f"Writing metadata CSV to {metadata_path}...")
    with metadata_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["doc_id", "category", "filename", "source_index"])
        for record in records:
            writer.writerow(
                [record.doc_id, record.category, record.filename, record.source_index]
            )

    print("Dataset download and export completed successfully.")


def validate_dataset(documents_dir: Path, metadata_path: Path) -> bool:
    """Validate saved text files and metadata.csv against all Phase 1 checks."""
    print("\n=== Phase 1 Dataset Validation Report ===")

    txt_files = sorted(documents_dir.glob("*.txt")) if documents_dir.exists() else []
    txt_file_count = len(txt_files)

    if not metadata_path.exists():
        print(f"[FAIL] Metadata file not found: {metadata_path}")
        return False

    with metadata_path.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        rows = list(reader)

    metadata_count = len(rows)
    category_counts = Counter(row["category"] for row in rows)
    num_categories = len(category_counts)

    missing_files: list[str] = []
    decode_errors: list[str] = []
    empty_files: list[str] = []

    for row in rows:
        file_path = documents_dir / row["filename"]
        if not file_path.is_file():
            missing_files.append(row["filename"])
            continue
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            decode_errors.append(f"{row['filename']}: {exc}")
            continue
        if not content or not content.strip():
            empty_files.append(row["filename"])

    # Also verify no stray/unindexed .txt files exist on disk
    metadata_filenames = {row["filename"] for row in rows}
    disk_filenames = {p.name for p in txt_files}
    unindexed_files = sorted(disk_filenames - metadata_filenames)

    checks = [
        (
            "Exactly 1,000 text files exist",
            txt_file_count == EXPECTED_TOTAL_DOCS,
            f"found {txt_file_count}",
        ),
        (
            "Exactly 1,000 metadata records exist",
            metadata_count == EXPECTED_TOTAL_DOCS,
            f"found {metadata_count}",
        ),
        (
            "All 20 categories are represented",
            num_categories == EXPECTED_CATEGORIES,
            f"found {num_categories}",
        ),
        (
            "Each category has exactly 50 documents",
            num_categories == EXPECTED_CATEGORIES
            and all(count == DOCS_PER_CATEGORY for count in category_counts.values()),
            f"min={min(category_counts.values(), default=0)}, max={max(category_counts.values(), default=0)}",
        ),
        (
            "No document is empty",
            len(empty_files) == 0 and txt_file_count == EXPECTED_TOTAL_DOCS,
            f"empty={len(empty_files)}",
        ),
        (
            "Every metadata filename points to an existing document",
            len(missing_files) == 0 and len(unindexed_files) == 0,
            f"missing={len(missing_files)}, unindexed={len(unindexed_files)}",
        ),
        (
            "All documents can be decoded as UTF-8",
            len(decode_errors) == 0 and txt_file_count == EXPECTED_TOTAL_DOCS,
            f"decode_errors={len(decode_errors)}",
        ),
    ]

    all_passed = True
    for label, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"[{status}] {label} ({detail})")

    print("\nCategory-wise document counts:")
    for category in sorted(category_counts):
        print(f"  - {category}: {category_counts[category]}")

    overall = "PASSED" if all_passed else "FAILED"
    print(f"\nOverall Validation Status: {overall}")
    return all_passed


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download and prepare the Phase 1 20 Newsgroups dataset subset."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files in dataset/documents/ and dataset/metadata.csv.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Skip download and validate existing dataset files only.",
    )
    return parser.parse_args()


def main() -> int:
    """Run Phase 1 dataset acquisition and validation."""
    args = parse_args()
    _, documents_dir, metadata_path = get_project_paths()

    if args.validate_only:
        return 0 if validate_dataset(documents_dir, metadata_path) else 1

    check_existing_data(documents_dir, metadata_path, force=args.force)
    records, skipped_empty = sample_20newsgroups(
        seed=SEED, docs_per_category=DOCS_PER_CATEGORY
    )

    if skipped_empty:
        total_skipped = sum(skipped_empty.values())
        print(
            f"Note: Skipped {total_skipped} empty source document(s) across "
            f"{len(skipped_empty)} category/categories before sampling."
        )

    save_dataset(records, documents_dir, metadata_path, force=args.force)
    valid = validate_dataset(documents_dir, metadata_path)
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
