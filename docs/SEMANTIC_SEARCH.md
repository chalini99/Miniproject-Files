# Semantic Search Architecture (`MINISEARCH AI`)

This document explains the Phase 7 independent semantic retrieval subsystem built using Hugging Face Sentence-Transformers (`src/embeddings/`), FAISS (`src/vector_store/`), and `SemanticSearchService` (`src/semantic/`).

> **Scope:** Phase 7 provides independent dense semantic retrieval. It works alongside the Phase 0–6 lexical components. Phase 8 hybrid retrieval is implemented separately in `src/hybrid/`; see [HYBRID_SEARCH.md](HYBRID_SEARCH.md).

---

## 1. Embedding Architecture

```mermaid
flowchart LR
    CORPUS["processed_documents.jsonl (normalized_text)"] --> EMB["HuggingFaceEmbeddingModel (all-MiniLM-L6-v2, CPU)"]
    EMB -->|"Batch float32 (1000 x 384) + L2 Norm"| ART["embeddings.npy + embedding_metadata.json"]
    ART --> FAISS["FaissVectorIndex (IndexFlatIP)"]
    FAISS --> STORE["faiss_index.faiss + faiss_metadata.json"]
    Q["User Query"] --> EMBQ["Encode Query + L2 Norm"]
    EMBQ -->|"Exact Inner Product = Cosine Sim"| STORE
    STORE -->|"Vector ID -> doc_id, category"| RES["SemanticSearchResponse"]
```

---

## 2. Model Selection & Rationale

| Candidate Model | Dimensions | Approx. Size / Params | CPU Speed | Retrieval Suitability | Choice |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **`sentence-transformers/all-MiniLM-L6-v2`** | **384** | **~90 MB / ~22.7M** | **Fast** | Strong general English sentence similarity & topic retrieval | **Selected** |
| `BAAI/bge-small-en-v1.5` | 384 | ~133 MB / ~33.4M | Moderate | Strong retrieval, ~47% more parameters on CPU | Not selected |
| `sentence-transformers/all-mpnet-base-v2` | 768 | ~438 MB / ~109M | Slow | High quality, 2× vector storage & ~3–4× slower on CPU | Not selected |
| `sentence-transformers/paraphrase-MiniLM-L3-v2` | 384 | ~69 MB / ~17M | Very fast | Smaller capacity, weaker semantic retrieval accuracy | Not selected |

**Selected Configuration:**
- **Model ID:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Dimension:** `384` (`float32`)
- **Device:** `cpu` (GPU not required)
- **Batch Size:** `32`
- **Normalization:** L2-normalized (`normalize_embeddings=True`)

---

## 3. Document Embedding Generation Workflow (`src/embeddings/`)

- Reads `dataset/processed/processed_documents.jsonl` deterministically without modifying it.
- Uses `normalized_text` (falling back to space-joined `tokens` if `normalized_text` is empty) because Transformer subword tokenizers benefit from natural phrasing and function words rather than stemmed/stopword-stripped tokens.
- Encodes in batches (`batch_size=32`), validates `(N, 384)` `float32` shape and finiteness, handles empty inputs without NaNs, and persists `embeddings.npy` + `embedding_metadata.json`.
- `scripts/generate_embeddings.py` checks `validate_existing_embeddings(...)` first and skips redundant regeneration unless `--force` is passed.

---

## 4. Vector Normalization & Cosine Similarity via FAISS `IndexFlatIP`

For two L2-normalized vectors $\hat{u} = \frac{u}{\|u\|_2}$ and $\hat{v} = \frac{v}{\|v\|_2}$:

$$\text{cosine\_similarity}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2} = \hat{u} \cdot \hat{v}$$

- `l2_normalize_vectors(...)` normalizes 1D query vectors and 2D document matrices to unit length (`float32`), keeping zero-norm fallback vectors at `0.0` without `NaN`s.
- `FaissVectorIndex` uses **`faiss.IndexFlatIP(384)`** (exact inner-product search). With normalized vectors, inner product equals **exact cosine similarity** in $[-1, 1]$ without requiring approximate quantization (IVF/HNSW) at 1,000-document scale.

---

## 5. Document-ID Mapping & Persistence (`src/vector_store/`)

FAISS assigns sequential integer vector IDs `0 .. N-1` in insertion order. `FaissVectorIndex` and `vector_storage.py` persist:

- `dataset/processed/faiss_index.faiss`: Binary `IndexFlatIP` artifact via `faiss.write_index`.
- `dataset/processed/faiss_metadata.json`: Format version (`1.0`), `index_type="IndexFlatIP"`, `metric="cosine_inner_product"`, `model_name`, `model_revision`, `embedding_dim`, `num_vectors`, and aligned `documents: [{vector_id, doc_id, category}]`.

On load (`load_vector_index`), `vector_storage.py` validates format version, index type, metric, model name/dimension compatibility, sequential vector IDs, and `raw_index.ntotal == num_vectors`.

---

## 6. CLI Examples

```powershell
# 1. Generate and persist 1,000-document embeddings (skips if valid artifacts exist)
.\.venv\Scripts\python.exe scripts\generate_embeddings.py

# 2. Build and validate FAISS IndexFlatIP store
.\.venv\Scripts\python.exe scripts\build_vector_index.py

# 3. Run semantic search queries
.\.venv\Scripts\python.exe scripts\semantic_search_cli.py --query "orbital spacecraft propulsion mission" --top-k 5
.\.venv\Scripts\python.exe scripts\semantic_search_cli.py --query "encryption cryptography privacy keys" --top-k 5

# 4. Interactive semantic search
.\.venv\Scripts\python.exe scripts\semantic_search_cli.py --interactive --top-k 5
```

---

## 7. Benchmark Results (`benchmarks/benchmark_semantic_search.py`)

Measured on `Windows-10-10.0.26300-SP0 | AMD64 | Python 3.11.9` (CPU, 1,000 documents, `all-MiniLM-L6-v2`, `dim=384`, `batch_size=32`):

| Metric | Measured Value |
| :--- | :--- |
| Model load time | `9.5511 s` |
| Document embedding generation (1,000 docs) | `26.5852 s` |
| Embedding throughput | `37.61 docs/s` |
| Embedding artifact size | `1,536,128 bytes` (`.npy`) + `102,795 bytes` (metadata) |
| FAISS `IndexFlatIP` build time | `5.298 ms` |
| FAISS index artifact size | `1,536,045 bytes` (`.faiss`) + `102,803 bytes` (metadata) |
| Warm query embedding latency (avg over 5 queries) | `11.30 ms` |
| Warm FAISS vector search latency (avg over 5 queries) | `0.326 ms` |
| Warm end-to-end semantic query latency (avg over 5 queries) | `11.66 ms` |
| Process Working Set (RSS) | `40.0 MiB` baseline → `507.6 MiB` after model → `560.3 MiB` after index/queries |

*(Timings depend on CPU hardware, OS caching, Python/PyTorch runtime, and batch size.)*

---

## 8. Limitations and evaluation status

- **Sequence Truncation:** `all-MiniLM-L6-v2` truncates inputs beyond 256 word pieces; long newsgroup threads only encode their leading portion (which includes `Subject` and early body text).
- **Exact Flat Scan Scaling:** `IndexFlatIP` is exact and takes `~0.33 ms` for 1,000 vectors; much larger corpora (100k–1M+) may later warrant IVF/HNSW.
- **Model Startup Latency:** Loading the sentence-transformer model adds startup cost. Reusing a `SemanticSearchService` instance amortizes that cost across queries. The hybrid CLI also defers semantic loading until a semantic or hybrid query is needed.
- **Retrieval evaluation:** The project provides ranking metric functions in `src/hybrid/evaluation.py`, but does not include a labeled relevance set or reported relevance results. The semantic benchmark measures latency and artifact sizes; it does not establish retrieval accuracy.
- **Hybrid integration:** `SemanticSearchService.search(query, top_k=...)` returns ranked document IDs, categories, cosine similarities, and ranks for fusion by the Phase 8 hybrid service.
