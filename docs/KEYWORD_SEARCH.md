# Keyword Search Engine (`MINISEARCH AI`)

This document explains the Phase 4 keyword retrieval system built on top of Phase 2 preprocessing (`src/preprocessing/`) and Phase 3's custom `HashMap`-backed `InvertedIndex` (`src/indexing/`).

---

## 1. Architecture Overview

```mermaid
flowchart LR
    Q["Raw User Query"] --> QP["QueryProcessor (Normalize, Tokenize, Remove Stopwords)"]
    QP -->|"unique_terms"| KS["KeywordSearchEngine"]
    IDX["Saved InvertedIndex (inverted_index.json)"] --> KS
    KS -->|"OR Union / AND Intersection"| SR["SearchResponse (Sorted SearchResults)"]
    SR --> RF["ResultFormatter (Readable Output)"]
```

---

## 2. Query Processing (`src/search/query_processor.py`)

`QueryProcessor` reuses `src.preprocessing.preprocess_text` with `PreprocessingConfig(apply_stemming=False, apply_lemmatization=False)` so queries undergo the **exact same** normalization, tokenization, and stopword removal as indexed documents (`filtered_tokens`):

1. **Preservation:** Keeps `original_query` verbatim for display.
2. **Normalization:** Applies Unicode NFKC normalization, lowercasing, URL/email removal, punctuation stripping, and whitespace collapsing via `normalize_text`.
3. **Tokenization:** Extracts deterministic tokens via `tokenize`.
4. **Stopword Filtering:** Filters English function words using `DEFAULT_STOPWORDS`.
5. **Deduplication:** Produces order-preserving `unique_terms` so repeated words in a query (e.g., `"python python machine"`) do not create duplicate postings lookups or inflate term-frequency totals.

If a query is empty, punctuation-only, or consists solely of stopwords, `ProcessedQuery.is_empty` is `True` and search safely returns `0` results.

---

## 3. Exact, OR, and AND Search (`src/search/keyword_search.py`)

### Exact Single-Term Search

- Query `"python"` normalizes to `("python",)`.
- Looks up `index.get_postings("python")` in `O(1)` average hash-table lookup time + `O(df log df)` postings retrieval.
- Returns every document containing `"python"`, preserving `doc_id`, `category`, matched term `("python",)`, and its `term_frequency`.

### Multi-Term OR Search (`mode="OR"`)

- Retrieves postings for each term in `unique_terms`.
- Aggregates document matches inside a custom `HashMap[_MatchAccumulator]` keyed by `doc_id`:
  - Tracks `matched_terms` (every query term present in that document).
  - Sums `total_term_frequency` across the matched query terms.
- Any document containing **at least one** query term is returned.

### Multi-Term AND Search (`mode="AND"`)

- Requires **every** term in `unique_terms` to appear in a document:
  1. Checks `index.get_document_frequency(term)` for each query term in `O(1)` average time.
  2. **Short-circuit:** If any term has `df == 0`, immediately returns `[]`.
  3. **Rarest-term-first intersection:** Sorts query terms by ascending `df`, iterates only over the postings of the rarest term, and checks `index.get_term_frequency(other_term, doc_id) > 0` for the remaining terms in `O(1)` average time per term.
- Avoids scanning the full corpus or materializing unnecessary postings lists for high-frequency terms.

### Deterministic Result Ordering

Results are sorted deterministically by:

1. Number of distinct matched query terms (descending)
2. Total matching term frequency (descending)
3. `doc_id` (ascending tie-breaker)

*(TF-IDF and BM25 ranking are provided by the separate Phase 5 ranking layer; see [RANKING_ALGORITHMS.md](RANKING_ALGORITHMS.md).)*

---

## 4. Time Complexity

Let `q` = number of unique query terms, `df_min` = smallest document frequency among query terms, and `df_i` = document frequency of query term `i`:

| Operation | Average Time Complexity | Notes |
| :--- | :--- | :--- |
| Query preprocessing | `O(len(query))` | Single pass normalize, tokenize, stopword filter |
| Exact single-term lookup | `O(1 + df log df)` | `HashMap` lookup + deterministic postings sort |
| Multi-term OR search | `O(sum(df_i log df_i) + R log R)` | `R` = number of unique matching documents |
| Multi-term AND search | `O(q log q + df_min * q + R log R)` | Short-circuits on unknown terms; rarest term drives candidates |

---

## 5. Running the CLI (`scripts/search_cli.py`)

The CLI loads `dataset/processed/inverted_index.json` once without rebuilding it:

```powershell
# Single-term search (default mode: OR)
.\.venv\Scripts\python.exe scripts\search_cli.py --query "python"

# Multi-term AND search
.\.venv\Scripts\python.exe scripts\search_cli.py --query "python machine" --mode AND

# Multi-term OR search with display limit
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --mode OR --limit 5

# Interactive mode
.\.venv\Scripts\python.exe scripts\search_cli.py --interactive --mode AND
```

---

## 6. Example Query Behavior

Given:

- `doc_001`: `python machine learning`
- `doc_002`: `python programming`
- `doc_003`: `machine learning algorithms`
- `doc_004`: `python machine learning programming`

| Query | Mode | Matched Document IDs |
| :--- | :--- | :--- |
| `"python"` | `OR` / `AND` | `doc_001`, `doc_002`, `doc_004` |
| `"python machine"` | `OR` | `doc_001`, `doc_004`, `doc_002`, `doc_003` (2-term matches first) |
| `"python machine"` | `AND` | `doc_001`, `doc_004` |
| `"python unknownterm"` | `AND` | *(none)* |
| `"python unknownterm"` | `OR` | `doc_001`, `doc_002`, `doc_004` |
