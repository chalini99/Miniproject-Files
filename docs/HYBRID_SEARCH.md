# Hybrid Search (`MINISEARCH AI`)

Phase 8 combines lexical BM25 retrieval and dense semantic retrieval with Reciprocal Rank Fusion (RRF). The implementation lives in `src/hybrid/` and composes the existing `RankingEngine` and `SemanticSearchService`; it does not alter BM25 or embedding scores.

## Components and modes

- `BM25`: lexical retrieval through `RankingEngine` with `RankingMethod.BM25` and OR candidate matching.
- `SEMANTIC`: Hugging Face query embedding followed by FAISS cosine-similarity retrieval.
- `HYBRID`: standard unweighted RRF over both ranked candidate lists.
- `WEIGHTED_HYBRID`: RRF contributions weighted by configurable lexical and semantic weights.

```mermaid
flowchart LR
    Q[HybridSearchRequest] --> H[HybridSearchService]
    H --> B[RankingEngine: BM25]
    H --> S[SemanticSearchService: embedding + FAISS]
    B --> F[Reciprocal Rank Fusion]
    S --> F
    F --> R[Explainable HybridSearchResponse]
```

## Fusion formulas and ordering

Ranks are one-based. A missing document in one result list contributes zero from that list:

```text
RRF(d) = 1 / (k + bm25_rank) + 1 / (k + semantic_rank)
Weighted_RRF(d) = lexical_weight * bm25_RRF(d)
                + semantic_weight * semantic_RRF(d)
```

The default smoothing constant is `k=60`. It must be finite and greater than zero. Each weight must be finite and non-negative; they are used directly and are not normalized. Both weights cannot be zero for weighted RRF. Duplicate document IDs in one input list retain their first occurrence. Fused results sort by descending final score, then ascending document ID for deterministic ties.

`HybridSearchItem` includes source ranks and raw scores, per-source RRF scores and weighted contributions, final score, and retrieval-source labels. For fused results, the weighted contributions sum to the final score. BM25-only and semantic-only modes expose the source score as the final score.

## Python API

```python
from pathlib import Path
from src.hybrid import HybridMode, HybridSearchRequest, HybridSearchService

service = HybridSearchService.from_artifacts(
    inverted_index_path=Path("dataset/processed/inverted_index.json"),
    faiss_index_path=Path("dataset/processed/faiss_index.faiss"),
    faiss_metadata_path=Path("dataset/processed/faiss_metadata.json"),
)
response = service.search(
    HybridSearchRequest(
        query="space orbit",
        mode=HybridMode.WEIGHTED_HYBRID,
        top_k=5,
        lexical_weight=0.6,
        semantic_weight=0.4,
    )
)
print(service.format_response(response))
```

`HybridSearchService(lexical_engine, semantic_service)` remains the direct constructor. The artifact factory is eager by default for compatibility. Its optional `lazy_semantic=True` defers loading the semantic model and FAISS index until the first semantic query and caches the resulting service. The hybrid CLI uses this mode, so BM25-only CLI searches need only the inverted index; semantic and hybrid searches load both retrievers. An interactive CLI session reuses the initialized services.

## CLI

```powershell
.\.venv\Scripts\python.exe scripts\hybrid_search_cli.py --query "space orbit" --mode bm25 --top-k 5
.\.venv\Scripts\python.exe scripts\hybrid_search_cli.py --query "orbital spacecraft propulsion" --mode semantic --top-k 5
.\.venv\Scripts\python.exe scripts\hybrid_search_cli.py --query "space orbit" --mode hybrid --top-k 5
.\.venv\Scripts\python.exe scripts\hybrid_search_cli.py --query "space orbit" --mode weighted_hybrid --lexical-weight 0.6 --semantic-weight 0.4
.\.venv\Scripts\python.exe scripts\hybrid_search_cli.py --interactive --mode hybrid
```

The default artifacts are `dataset/processed/inverted_index.json`, `faiss_index.faiss`, and `faiss_metadata.json`. Override them with `--inverted-index-path`, `--faiss-index-path`, and `--faiss-metadata-path`. `--candidate-k` controls the pool depth passed from each retriever; without it the pool depth is `max(top_k * 3, 50)`.

## Tests, evaluation, and benchmarks

`tests/test_fusion.py` covers formula examples, missing-list entries, duplicate IDs, invalid values, and deterministic ties. `tests/test_hybrid_search.py` covers hybrid orchestration, contribution explanations, baselines, CLI behavior, evaluation metrics, and lazy semantic initialization. The hybrid orchestration tests use mock retrievers; semantic artifact integration is tested separately.

`src/hybrid/evaluation.py` implements precision@k, recall@k, reciprocal rank, MRR, and nDCG. These functions require supplied relevance judgments. No labeled query/document judgments or retrieval-accuracy results are bundled, so the project does not claim proven relevance quality.

Run `python benchmarks/benchmark_hybrid_search.py` to measure cold loading and warm latency for all four modes. It uses `time.perf_counter()` and reports component timings; latency results do not measure retrieval accuracy. It does not regenerate persisted artifacts.

## Planned work

LangGraph orchestration and a Streamlit dashboard remain planned. They are outside Phase 8.
