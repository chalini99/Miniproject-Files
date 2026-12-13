"""Phase 7 CLI script to generate and persist document embeddings.

Usage:
    python scripts/generate_embeddings.py
    python scripts/generate_embeddings.py --batch-size 32
    python scripts/generate_embeddings.py --force
    python scripts/generate_embeddings.py --validate-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddingArtifactError,
    EmbeddingModelConfig,
    HuggingFaceEmbeddingModel,
    generate_document_embeddings,
    save_embeddings,
    validate_existing_embeddings,
)

EXPECTED_DOCUMENT_COUNT = 1000


def get_default_paths() -> tuple[Path, Path, Path]:
    """Return (processed_jsonl, embeddings_npy, embedding_metadata_json)."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    return (
        processed_dir / "processed_documents.jsonl",
        processed_dir / "embeddings.npy",
        processed_dir / "embedding_metadata.json",
    )


def _positive_int(raw_value: str) -> int:
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw_value!r}.") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("Value must be at least 1.")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate Hugging Face sentence embeddings for processed documents."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Hugging Face model ID (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=32,
        help="Batch size for embedding generation (default: 32).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate and overwrite existing embedding artifacts.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing embedding artifacts without generating.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Generate, persist, and validate document embeddings."""
    args = parse_args(argv)
    jsonl_path, embeddings_path, metadata_path = get_default_paths()

    if args.validate_only:
        ok, message = validate_existing_embeddings(
            embeddings_path,
            metadata_path,
            expected_model_name=args.model_name,
            expected_doc_count=EXPECTED_DOCUMENT_COUNT,
        )
        print(f"[{'PASS' if ok else 'FAIL'}] {message}")
        return 0 if ok else 1

    # Skip regeneration if valid artifacts already exist and --force was not passed.
    if (embeddings_path.exists() or metadata_path.exists()) and not args.force:
        valid, message = validate_existing_embeddings(
            embeddings_path,
            metadata_path,
            expected_model_name=args.model_name,
            expected_doc_count=EXPECTED_DOCUMENT_COUNT,
        )
        if valid:
            print(
                f"[SKIPPED] Valid embedding artifacts already exist: {message}\n"
                "Pass --force to regenerate."
            )
            return 0
        print(
            f"[ABORTED] Existing embedding artifacts are present but invalid ({message}).\n"
            "Re-run with --force to regenerate cleanly.",
            file=sys.stderr,
        )
        return 1

    print(f"Loading embedding model {args.model_name!r} on CPU...")
    model_start = time.perf_counter()
    model = HuggingFaceEmbeddingModel(
        EmbeddingModelConfig(
            model_name=args.model_name,
            device="cpu",
            normalize_embeddings=True,
            batch_size=args.batch_size,
        )
    )
    model.load()
    model_load_elapsed = time.perf_counter() - model_start
    print(
        f"Model loaded in {model_load_elapsed:.3f} s "
        f"(dim={model.embedding_dimension}, revision={model.model_revision})."
    )

    print(f"Generating embeddings from {jsonl_path} (batch_size={args.batch_size})...")
    try:
        corpus = generate_document_embeddings(
            jsonl_path,
            model,
            batch_size=args.batch_size,
            progress_callback=lambda done, total: (
                print(f"  Embedded {done}/{total} documents...")
                if (done % 200 == 0 or done == total)
                else None
            ),
        )
        emb_size, meta_size = save_embeddings(
            corpus,
            embeddings_path,
            metadata_path,
            force=args.force,
        )
    except (FileNotFoundError, FileExistsError, EmbeddingArtifactError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    ok, message = validate_existing_embeddings(
        embeddings_path,
        metadata_path,
        expected_model_name=args.model_name,
        expected_doc_count=EXPECTED_DOCUMENT_COUNT,
    )
    throughput = len(corpus.doc_ids) / max(1e-6, corpus.generation_time_seconds)

    print("\n=== Phase 7 Embedding Generation Summary ===")
    print(f"Model             : {corpus.model_name} (rev={corpus.model_revision})")
    print(f"Documents embedded: {len(corpus.doc_ids)}")
    print(f"Embedding dim     : {corpus.embedding_dim}")
    print(f"Generation time   : {corpus.generation_time_seconds:.3f} s ({throughput:.2f} docs/s)")
    print(f"Embeddings file   : {embeddings_path} ({emb_size:,} bytes)")
    print(f"Metadata file     : {metadata_path} ({meta_size:,} bytes)")
    print(f"Validation status : {'PASSED' if ok else 'FAILED'} ({message})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
