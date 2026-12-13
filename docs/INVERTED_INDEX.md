# Custom Hash Map & Inverted Index Architecture (`MINISEARCH AI`)

This document explains the Phase 3 data structures and indexing architecture implemented in `src/indexing/`.

---

## 1. What Is a Hash Map?

A **Hash Map** (hash table) is an associative data structure that stores `(key, value)` pairs and supports near-constant-time (`O(1)` average) insertion, lookup, and deletion. Instead of scanning a list linearly (`O(n)`), a hash map converts a key into an integer array index via a **hash function**:

```text
bucket_index = hash_fn(key) % capacity
```

In `src/indexing/hash_map.py`, `HashMap` uses a Python `list` (`_buckets`) as its underlying bucket array rather than wrapping Python's built-in `dict`.

---

## 2. Custom Hash Function (64-bit FNV-1a)

To keep hashing deterministic across runs (unlike Python's built-in `hash()`, which randomizes string hashes per process via `PYTHONHASHSEED`), `HashMap` uses **64-bit FNV-1a**:

1. Initialize `h = 14695981039346656037` (`FNV_OFFSET_BASIS`).
2. For each byte `b` in `key.encode("utf-8")`:
   - `h = h ^ b`
   - `h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF`
3. Map to bucket: `h % capacity`.

FNV-1a processes every byte of the UTF-8 string, avoids integer overflow via 64-bit masking, and distributes similar strings (e.g. `doc_00001`, `doc_00002`) across different buckets.

---

## 3. Hash Collisions & Separate Chaining

A **hash collision** occurs when two distinct keys map to the same bucket index:

```text
bucket_index("alpha") == bucket_index("omega")
```

Because the bucket array has finite size, collisions are inevitable as keys are added.

`HashMap` resolves collisions using **separate chaining with singly linked nodes** (`_ChainNode` with `__slots__ = ("key", "value", "next")`):

```mermaid
flowchart LR
    B["Bucket Array"] --> B0["Bucket 0: None"]
    B --> B1["Bucket 1"]
    B --> B2["Bucket 2: None"]
    B1 --> N1["Node('system', entry1)"]
    N1 --> N2["Node('python', entry2)"]
    N2 --> N3["None"]
```

- On **`put(key, value)`**: Traverse the bucket's chain. If `node.key == key`, update `node.value` in place (no duplicate keys). Otherwise, prepend a new `_ChainNode`.
- On **`get(key)` / `contains(key)`**: Traverse only that bucket's short chain comparing `node.key == key`.
- On **`remove(key)`**: Unlink the matching `_ChainNode` from the chain cleanly.

---

## 4. Dynamic Resizing (Rehashing)

As `size` grows relative to `capacity`, chains lengthen and lookup degrades toward `O(n)`. The **load factor** measures fullness:

```text
load_factor = size / capacity
```

When inserting a new key would push `(size + 1) / capacity > load_factor_threshold` (default `0.75`), `HashMap`:

1. Allocates a new bucket array of size `capacity * 2`.
2. Recomputes `bucket_index(node.key, new_capacity)` for every existing `_ChainNode`.
3. Re-links every node into the new bucket array without losing any entries.

This keeps average chain length bounded and preserves **O(1) amortized** insertion time.

---

## 5. What Is an Inverted Index?

An **Inverted Index** maps each unique vocabulary **term** to a **postings list** of documents in which that term appears:

```text
"python"   -> [Posting("doc_00001", tf=2), Posting("doc_00005", tf=1)]
"machine"  -> [Posting("doc_00002", tf=1), Posting("doc_00005", tf=3)]
"learning" -> [Posting("doc_00003", tf=1), Posting("doc_00005", tf=2)]
```

In `src/indexing/inverted_index.py`:

- `_index` is a `HashMap[_TermEntry]` mapping `term -> _TermEntry`.
- Each `_TermEntry` stores:
  - `postings`: `HashMap[int]` mapping `doc_id -> term_frequency` (guaranteeing no duplicate `doc_id`s per term).
  - `document_frequency`: `int` (number of distinct documents containing the term).
- `_documents` is a `HashMap[DocumentRecord]` acting as a **forward index** (`doc_id -> (category, length, unique_terms)`), enabling `O(U_d)` document removal and orphan-term cleanup.

---

## 6. Term Frequency (TF) vs. Document Frequency (DF)

| Metric | Scope | Definition | Example (`"python"` in `doc_1` x3, `doc_2` x1) |
| :--- | :--- | :--- | :--- |
| **Term Frequency (TF)** | Per `(term, doc_id)` | How many times `term` appears inside document `doc_id`. | `TF("python", "doc_1") = 3`, `TF("python", "doc_2") = 1` |
| **Document Frequency (DF)** | Per `term` (corpus-wide) | How many distinct documents contain `term` at least once. | `DF("python") = 2` |

Both metrics are maintained incrementally on `add_document` and `remove_document`.

---

## 7. Time Complexity of Major Operations

Let `n` = entries in `HashMap`, `L` = tokens in a document, `U_d` = unique terms in document `d`, `df` = document frequency of a term, and `V` = vocabulary size.

| Component | Operation | Average Time | Worst Case |
| :--- | :--- | :--- | :--- |
| `HashMap` | `put(key, value)` | `O(1)` amortized | `O(n)` |
| `HashMap` | `get(key)` / `contains(key)` | `O(1)` | `O(n)` |
| `HashMap` | `remove(key)` | `O(1)` | `O(n)` |
| `HashMap` | `keys()` / `values()` / `items()` | `O(capacity + n)` | `O(capacity + n)` |
| `InvertedIndex` | `add_document(doc_id, tokens)` | `O(L + U_d log U_d)` | `O(L + U_d * n)` |
| `InvertedIndex` | `remove_document(doc_id)` | `O(U_d)` | `O(U_d * n)` |
| `InvertedIndex` | `get_document_frequency(term)` | `O(1)` | `O(V)` |
| `InvertedIndex` | `get_term_frequency(term, doc_id)` | `O(1)` | `O(V + df)` |
| `InvertedIndex` | `get_postings(term)` / `search_exact(term)` | `O(df log df)` (sorted) | `O(V + df log df)` |
| `InvertedIndex` | `get_vocabulary()` | `O(V log V)` (sorted) | `O(V log V)` |

---

## 8. How the Index Builder Works

`src/indexing/index_builder.py` (`build_index_from_jsonl`) streams `dataset/processed/processed_documents.jsonl` one line at a time:

```mermaid
flowchart LR
    A["processed_documents.jsonl"] --> B["Validate JSONL Line & Required Fields"]
    B --> C["Check Duplicate doc_id"]
    C --> D["InvertedIndex.add_document(doc_id, filtered_tokens, category)"]
    D --> E["IndexBuildSummary (index, counts, build_time_seconds)"]
```

- Uses `filtered_tokens` (stop-word-filtered tokens from Phase 2) as the primary indexing tokens.
- Raises `IndexBuildError` with the exact line number on malformed JSON, missing fields (`doc_id`, `category`, `filtered_tokens`), invalid types, or duplicate `doc_id`s.

---

## 9. Saving, Reloading, and Validating the Index

`src/indexing/index_storage.py` persists the index to UTF-8 JSON (`dataset/processed/inverted_index.json`):

```python
from pathlib import Path
from src.indexing import build_index_from_jsonl, load_index, save_index

summary = build_index_from_jsonl(Path("dataset/processed/processed_documents.jsonl"))
save_index(summary.index, Path("dataset/processed/inverted_index.json"), force=True)

restored = load_index(Path("dataset/processed/inverted_index.json"))
```

- `save_index(..., force=False)` refuses to overwrite existing files accidentally.
- `load_index(...)` checks `format_version`, validates every document entry, verifies `document_frequency == len(postings)` and `term_frequency >= 1`, checks `index_metadata` counts, and verifies reconstructed document lengths and unique-term counts.
- `scripts/build_index.py` runs build, save, reload-equivalence comparison, and summary statistics from the command line.
