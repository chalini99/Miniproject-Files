"""Setup helper to download required NLTK corpora for Phase 2 lemmatization.

Required resources:
    - wordnet
    - omw-1.4

Usage:
    python scripts/setup_nltk.py
    python scripts/setup_nltk.py --download-dir .venv/nltk_data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nltk

REQUIRED_RESOURCES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("wordnet", ("corpora/wordnet", "corpora/wordnet.zip")),
    ("omw-1.4", ("corpora/omw-1.4", "corpora/omw-1.4.zip")),
)


def get_default_download_dir() -> Path | None:
    """Prefer workspace .venv/nltk_data when present so NLTK finds data reliably."""
    project_root = Path(__file__).resolve().parent.parent
    venv_dir = project_root / ".venv"
    if venv_dir.is_dir():
        return venv_dir / "nltk_data"
    return None


def resource_exists(candidate_paths: tuple[str, ...]) -> bool:
    """Return True if an NLTK resource (dir or .zip) exists in configured paths."""
    for resource_path in candidate_paths:
        try:
            nltk.data.find(resource_path)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_resources(download_dir: Path | None = None) -> bool:
    """Verify and download missing NLTK resources required for WordNet lemmatization."""
    target_dir = download_dir or get_default_download_dir()
    if target_dir is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
        if str(target_dir) not in nltk.data.path:
            nltk.data.path.insert(0, str(target_dir))

    all_ok = True
    for package_name, resource_path in REQUIRED_RESOURCES:
        if resource_exists(resource_path):
            print(f"[OK] NLTK resource '{package_name}' is already available.")
            continue

        print(f"Downloading NLTK resource '{package_name}'...")
        kwargs: dict[str, object] = {"quiet": False}
        if target_dir is not None:
            kwargs["download_dir"] = str(target_dir)

        success = nltk.download(package_name, **kwargs)
        if success and resource_exists(resource_path):
            print(f"[OK] Downloaded and verified '{package_name}'.")
        else:
            print(f"[ERROR] Failed to download/verify '{package_name}'.")
            all_ok = False

    return all_ok


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Download required NLTK resources (wordnet, omw-1.4)."
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=None,
        help="Optional directory to store NLTK corpora (defaults to .venv/nltk_data if present).",
    )
    return parser.parse_args()


def main() -> int:
    """Run NLTK resource setup and verification."""
    args = parse_args()
    ok = ensure_nltk_resources(download_dir=args.download_dir)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
