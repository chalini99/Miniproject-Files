"""Phase 7 CLI script to build and validate the persisted FAISS IndexFlatIP store.

Usage:
    python scripts/build_vector_index.py
    python scripts/build_vector_index.py --force
    python scripts/build_vector_index.py --validate-only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import EmbeddingArtifactError, load_embeddings
from src.vector_store import (
    FaissVectorIndex,
    VectorStoreError,
    load_vector_index,
    save_vector_index,
)

EXPECTED_DOCUMENT_COUNT = 1000


def get_default_paths() -> tuple[Path, Path, Path, Path]:
    """Return (embeddings_npy, embedding_meta_json, faiss_index, faiss_meta_json)."""
    processed_dir = PROJECT_ROOT / "dataset" / "processed"
    return (
        processed_dir / "embeddings.npy",
        processed_dir / "embedding_metadata.json",
        processed_dir / "faiss_index.faiss",
        processed_dir / "faiss_metadata.json",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Build and validate the FAISS IndexFlatIP vector store."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing FAISS index artifacts.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing FAISS index artifacts without rebuilding.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build, save, reload, and validate the FAISS IndexFlatIP vector index."""
    args = parse_args(argv)
    emb_path, emb_meta_path, faiss_path, faiss_meta_path = get_default_paths()

    if args.validate_only:
        try:
            loaded_idx, loaded_meta = load_vector_index(faiss_path, faiss_meta_path)
        except (FileNotFoundError, VectorStoreError) as exc:
            print(f"[FAIL] {exc}", file=sys.stderr)
            return 1

        count_ok = loaded_idx.size == EXPECTED_DOCUMENT_COUNT
        print(
            f"[{'PASS' if count_ok else 'FAIL'}] FAISS IndexFlatIP valid: "
            f"vectors={loaded_idx.size}, dim={loaded_idx.dimension}, "
            f"model={loaded_meta.get('model_name')}"
        )
        return 0 if count_ok else 1

    if (faiss_path.exists() or faiss_meta_path.exists()) and not args.force:
        print(
            f"[ABORTED] Vector index artifacts already exist ({faiss_path} / {faiss_meta_path}).\n"
            "Pass --force to rebuild, or --validate-only to check existing artifacts.",
            file=sys.stderr,
        )
        return 1

    try:
        corpus = load_embeddings(emb_path, emb_meta_path)
    except (FileNotFoundError, EmbeddingArtifactError) as exc:
        print(
            f"[ERROR] Failed to load document embeddings: {exc}\n"
            "Run scripts/generate_embeddings.py first.",
            file=sys.stderr,
        )
        return 1

    build_start = time.perf_counter()
    vector_index = FaissVectorIndex(dimension=corpus.embedding_dim)
    vector_index.add_embeddings(
        corpus.embeddings,
        corpus.doc_ids,
        corpus.categories,
    )
    build_elapsed = time.perf_counter() - build_start

    try:
        idx_size, meta_size = save_vector_index(
            vector_index,
            faiss_path,
            faiss_meta_path,
            model_name=corpus.model_name,
            model_revision=corpus.model_revision,
            force=args.force,
        )
        reloaded, _ = load_vector_index(
            faiss_path,
            faiss_meta_path,
            expected_model_name=corpus.model_name,
            expected_dim=corpus.embedding_dim,
        )
    except (FileExistsError, FileNotFoundError, VectorStoreError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    integrity_ok = (
        reloaded.size == len(corpus.doc_ids)
        and reloaded.dimension == corpus.embedding_dim
        and reloaded.doc_ids == corpus.doc_ids
    )

    print("=== Phase 7 FAISS Vector Index Build Summary ===")
    print("Index type        : IndexFlatIP (exact cosine similarity)")
    print(f"Model             : {corpus.model_name} (rev={corpus.model_revision})")
    print(f"Vectors indexed   : {reloaded.size}")
    print(f"Embedding dim     : {reloaded.dimension}")
    print(f"Index build time  : {build_elapsed * 1000:.3f} ms")
    print(f"FAISS index file  : {faiss_path} ({idx_size:,} bytes)")
    print(f"FAISS meta file   : {faiss_meta_path} ({meta_size:,} bytes)")
    print(f"Validation status : {'PASSED' if integrity_ok else 'FAILED'}")
    return 0 if integrity_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
