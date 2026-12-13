# Dataset Documentation — MINISEARCH AI

## Overview

- **Dataset Name:** 20 Newsgroups
- **Official Source:** [scikit-learn `fetch_20newsgroups`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html) (`subset="all"`)
- **Number of Categories:** 20
- **Selected Documents:** 1,000 total (exactly 50 documents per category)
- **Random Seed:** `42`

## Sampling Strategy

The complete 20 Newsgroups corpus (`subset="all"`) is loaded via scikit-learn with no content stripping (`remove=()`). Non-empty source documents are grouped by category (`dataset.target_names`), and exactly 50 documents per category are selected via deterministic random sampling using Python's `random.Random(42).sample(...)`.

Selected documents are saved as individual UTF-8 `.txt` files inside `dataset/documents/` using zero-padded, stable identifiers (`doc_00001.txt` through `doc_01000.txt`), alongside an index manifest at `dataset/metadata.csv` containing:

- `doc_id`: Stable identifier (`doc_00001` – `doc_01000`)
- `category`: Newsgroups category name
- `filename`: Saved `.txt` filename in `dataset/documents/`
- `source_index`: Original document index in `fetch_20newsgroups(subset="all")`

## Reproducing the Dataset Download

From the project root on Windows PowerShell (using the existing virtual environment):

```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py
```

To guard against accidental overwrites, the script aborts if `dataset/documents/` or `dataset/metadata.csv` already contains data. Pass `--force` to intentionally overwrite existing files, or `--validate-only` to re-run integrity checks without downloading:

```powershell
.\.venv\Scripts\python.exe scripts/download_dataset.py --validate-only
.\.venv\Scripts\python.exe scripts/download_dataset.py --force
```

## Why Original Text Is Preserved

During Phase 1, documents are saved verbatim without removing email headers, footers, or quoted replies, and without applying any tokenization, lowercasing, stopword removal, or normalization. Preserving the raw corpus ensures:

1. **Clean Separation of Concerns:** Acquisition (Phase 1) remains decoupled from text preprocessing and normalization (Phase 2).
2. **Reproducibility & Ablations:** Phase 2 and later ranking/retrieval experiments can compare different cleaning strategies (e.g., keeping vs. stripping headers/quotes) against the exact same 1,000 source documents without re-downloading.
3. **Traceability:** Raw files match their `source_index` in `dataset/metadata.csv` one-to-one.
