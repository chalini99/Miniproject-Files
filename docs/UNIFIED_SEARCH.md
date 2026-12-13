# Unified Search Integration (`MINISEARCH AI`)

This document describes the Phase 6 unified lexical search facade implemented in `src/search/search_models.py` and `src/search/search_service.py`, integrating Phase 2 preprocessing, Phase 3 indexing, Phase 4 Boolean keyword retrieval, and Phase 5 TF-IDF / BM25 ranking.

---

## 1. Unified Architecture & Execution Flow

`UnifiedSearchService` acts as a thin coordinator over existing components without duplicating query normalization, inverted-index postings lookup, or scoring math:

```mermaid
flowchart LR
    REQ["SearchRequest (query, mode, ranking, limit)"] --> SVC["UnifiedSearchService"]
    SVC --> QP["QueryProcessor (Phase 2 Pipeline)"]
    QP -->|"ranking == none"| KS["KeywordSearchEngine (OR / AND)"]
    QP -->|"ranking == tfidf / bm25"| RE["RankingEngine (TFIDFScorer / BM25Scorer)"]
    IDX["InvertedIndex (Custom HashMap)"] --> KS
    IDX --> RE
    KS --> RESP["UnifiedSearchResponse"]
    RE --> RESP
    RESP --> FMT["format_unified_search_response"]
```

---

## 2. Request and Response Structures (`src/search/search_models.py`)

### `SearchRequest`

| Field | Type | Default | Validation Rules |
| :--- | :--- | :--- | :--- |
| `query` | `str \| None` | *(required)* | Must be `str` or `None` (`TypeError` otherwise). |
| `mode` | `SearchMode \| str` | `SearchMode.OR` | Case-insensitive `"AND"` or `"OR"` (`ValueError` otherwise). |
| `ranking` | `UnifiedRankingMethod \| str` | `UnifiedRankingMethod.NONE` | Case-insensitive `"none"`, `"tfidf"`, or `"bm25"`. |
| `limit` | `int \| None` | `None` | Must be integer `>= 1` or `None` (`bool` rejected). |

### `UnifiedSearchResponse` & `UnifiedSearchItem`

- `UnifiedSearchResponse` returns:
  - `original_query`, `normalized_query`, `processed_terms`
  - `mode` (`SearchMode.AND` / `SearchMode.OR`), `ranking` (`UnifiedRankingMethod`)
  - `total_matches` (full match count before slicing by `limit`)
  - `results` (`tuple[UnifiedSearchItem, ...]`)
  - `execution_time_ms` (warm query execution time in milliseconds, separate from cold index load)
  - `explanation_summary`
- Each `UnifiedSearchItem` returns:
  - `doc_id`, `category`, `matched_terms`
  - `term_frequencies` (`tuple[tuple[str, int], ...]`) and `total_term_frequency`
  - `score` (`None` when `ranking="none"`, float relevance score when `tfidf`/`bm25`)
  - `explanation` (`ScoreExplanation` containing exact `algorithm`, `formula_summary`, per-term `TermContribution` entries for ranked modes, and active parameter metadata)

---

## 3. Supported Search Modes & Ranking Options

- **Search Modes:**
  - `OR`: Matches documents containing at least one preprocessed query term.
  - `AND`: Matches documents containing all preprocessed query terms (rarest-term-first intersection).
- **Ranking Options:**
  - `none`: Unranked Boolean keyword matching ordered by `(-matched_term_count, -total_term_frequency, doc_id)`.
  - `tfidf`: Normalized TF × smoothed IDF with IDF query weighting (`Score(d, q) = sum(TF-IDF(t, d) * IDF(t))`), sorted by `(-score, doc_id)`.
  - `bm25`: Okapi BM25 (`k1=1.5`, `b=0.75`, corpus `avgdl`), sorted by `(-score, doc_id)`.

---

## 4. Example Usage

### Python API

```python
from pathlib import Path
from src.search import SearchMode, SearchRequest, UnifiedRankingMethod, UnifiedSearchService

# Load index once and reuse across queries
service = UnifiedSearchService.from_index_file(
    Path("dataset/processed/inverted_index.json")
)

response = service.search(
    SearchRequest(
        query="space orbit",
        mode=SearchMode.OR,
        ranking=UnifiedRankingMethod.BM25,
        limit=5,
    )
)
print(service.format_response(response))
```

### Command-Line Interface (`scripts/search_cli.py`)

```powershell
# Unranked keyword search (default --ranking none)
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --mode AND --limit 5

# TF-IDF ranked search
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --ranking tfidf --limit 5

# BM25 ranked search
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --ranking bm25 --limit 5

# Interactive mode (loads index once)
.\.venv\Scripts\python.exe scripts\search_cli.py --interactive --ranking bm25
```

---

## 5. Error Handling

- **Invalid inputs (`SearchRequest` / `UnifiedSearchService.search`):** Raises explicit `TypeError` (non-string query/mode/ranking, boolean/non-integer limit) or `ValueError` (unsupported mode/ranking, `limit < 1`).
- **Missing or corrupted index files:** `UnifiedSearchService.from_index_file` propagates `FileNotFoundError` and `IndexStorageError`; `scripts/search_cli.py` catches both, prints actionable messages to `stderr`, and exits with code `1`.
- **Empty or stopword-only queries:** Safely returns `total_matches=0`, `results=()`, and an informative no-match message without raising exceptions.

---

## 6. Performance Observations (Cold Load vs. Warm Query)

Measured via `benchmarks/benchmark_unified_search.py` on the 1,000-document index (`13.00 MiB`, `35,195` terms, `126,825` postings):

1. **Cold Load Breakdown (no `tracemalloc`):** `2.2405 s` total (`0.0436 s` UTF-8 file read, `0.2845 s` `json.loads`, `1.9124 s` `HashMap` / `InvertedIndex` reconstruction).
2. **Root Cause of Phase 5's ~29.77 s Load Timing:** Wrapping `load_index` inside `tracemalloc.start()` intercepts hundreds of thousands of short-lived object allocations during token expansion (`[term] * tf`) and pure-Python FNV-1a byte hashing, adding ~13x–22.7x instrumentation overhead (`50.8924 s` with `tracemalloc` vs `2.2405 s` without it).
3. **Memory During Load:** `tracemalloc` measured `23.13 MiB` retained in memory after loading and `79.78 MiB` peak during JSON parsing + token-list reconstruction.
4. **Warm Query Execution:** Once loaded (`UnifiedSearchService` init `4.469 ms`), warm queries run in single-digit milliseconds (`none`: avg `2.884 ms`, `tfidf`: avg `10.251 ms`, `bm25 (OR)`: avg `9.640 ms`, `bm25 (AND)`: avg `1.181 ms` across 5 representative queries).
5. **Reuse Recommendation:** Always load `UnifiedSearchService.from_index_file(...)` once per process/session rather than reloading per query.

---

## 7. Semantic and hybrid search components

`UnifiedSearchService` remains the Phase 6 lexical facade. Semantic retrieval is available separately through `SemanticSearchService` in `src/semantic/`. Hybrid retrieval composes `RankingEngine` BM25 results with semantic FAISS results through RRF in `HybridSearchService` in `src/hybrid/`; it does not add a hybrid ranking option to `UnifiedRankingMethod`.

See [SEMANTIC_SEARCH.md](SEMANTIC_SEARCH.md) and [HYBRID_SEARCH.md](HYBRID_SEARCH.md) for their APIs and CLI examples. Relevance metric functions are implemented, but there is no bundled relevance-judgment set or published accuracy evaluation. The benchmark scripts report runtime measurements, not retrieval quality.
