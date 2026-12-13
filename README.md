# MINISEARCH AI

**An Intelligent Hybrid Search Engine with Agentic AI, Semantic Retrieval and DSA-Based Ranking**

## Overview

MINISEARCH AI is a modular Python 3.11+ search engine that combines a custom HashMap-backed inverted index, lexical retrieval and ranking, Hugging Face sentence embeddings, FAISS vector search, and BM25/semantic Reciprocal Rank Fusion.

**Current status:** Phases 0 through 8 are implemented. This includes data preparation, preprocessing, inverted indexing, keyword retrieval, TF-IDF/BM25 ranking, unified lexical search, semantic retrieval, and hybrid search. Agentic orchestration and the Streamlit dashboard remain planned work.

## Implemented capabilities

- Custom separate-chaining `HashMap` and persisted inverted index.
- OR/AND keyword search with shared query preprocessing.
- TF-IDF and Okapi BM25 scoring and ranking.
- Hugging Face `sentence-transformers/all-MiniLM-L6-v2` embeddings and exact cosine retrieval through FAISS `IndexFlatIP`.
- BM25-only, semantic-only, standard RRF, and weighted RRF search.
- CLI tools, artifact validators, benchmarks, and retrieval metric functions.

Tests cover the implemented packages, including unit tests and mocked service/CLI integration tests. Retrieval evaluation functions are available, but the repository does not include a relevance-judgment set or published evaluation results. Latency benchmarks measure runtime and do not establish retrieval accuracy.

## Planned work

- LangGraph-based agentic orchestration.
- Streamlit dashboard.

## Project structure

```text
src/                 Core packages: preprocessing, indexing, search, ranking,
                     embeddings, vector_store, semantic, and hybrid
scripts/             Dataset, artifact, lexical, semantic, and hybrid CLIs
benchmarks/          Runtime benchmarks for indexing and retrieval
tests/               Unit and integration tests
docs/                Component and integration documentation
dataset/             Local raw corpus and persisted processed artifacts
requirements.txt     Python dependencies
```

## Setup

- Python 3.11 or higher
- Windows and other platforms supported by the installed dependencies

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Search examples

```powershell
# Unified lexical BM25
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --ranking bm25 --limit 5

# Dense semantic retrieval
.\.venv\Scripts\python.exe scripts\semantic_search_cli.py --query "orbital spacecraft propulsion" --top-k 5

# Hybrid BM25 + semantic Reciprocal Rank Fusion
.\.venv\Scripts\python.exe scripts\hybrid_search_cli.py --query "space orbit" --mode hybrid --top-k 5

# Weighted Reciprocal Rank Fusion
.\.venv\Scripts\python.exe scripts\hybrid_search_cli.py --query "space orbit" --mode weighted_hybrid --lexical-weight 0.6 --semantic-weight 0.4
```

See [Hybrid Search](docs/HYBRID_SEARCH.md), [Unified Search](docs/UNIFIED_SEARCH.md), [Semantic Search](docs/SEMANTIC_SEARCH.md), and [Ranking Algorithms](docs/RANKING_ALGORITHMS.md).

## System architecture

The system uses four main layers:

1. **Preparation and indexing:** raw 20 Newsgroups documents are normalized and
   indexed in a custom separate-chaining HashMap-backed inverted index.
2. **Retrieval:** BM25 provides lexical ranking, while SentenceTransformers
   produce 384-dimensional embeddings and FAISS `IndexFlatIP` provides exact
   cosine semantic retrieval.
3. **Fusion:** standard or weighted Reciprocal Rank Fusion combines ranked
   BM25 and semantic candidates.
4. **RAG integration:** LangGraph coordinates retrieval and RAG, while
   `ContextBuilder`, `CitationManager`, and the Ollama adapter produce bounded,
   source-aware answers.

The custom data structures and ranking code remain independent of third-party
search implementations. The FAISS index, metadata, embeddings, and inverted
index are loaded from `dataset/processed/`; these artifacts are not rebuilt
by normal application startup.

## Backend API

Start the backend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

- `GET /api/health` returns application health.
- `POST /api/search` accepts `query`, `mode`, and `top_k`.
- `GET /api/documents` supports `offset`, `limit`, `category`, and `search`.
- `GET /api/documents/{doc_id}` returns document metadata and original text.
- Swagger UI is available at `http://127.0.0.1:8000/docs`.

Supported search modes are `bm25`, `semantic`, `hybrid`, and
`weighted_hybrid`. Search requests require a non-empty query and a top-k value
from 1 through 20.

## Ollama environment

The default LLM configuration remains:

```text
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2:1b
OLLAMA_BASE_URL=http://localhost:11434
LLM_TIMEOUT=30
```

These values can be overridden without changing the project default. Ollama
must be running and the configured model must exist locally for generated
answers. If generation or citation validation fails, the API returns clearly
labelled document excerpts instead of treating them as AI synthesis.

## Frontend

```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

The React interface is available at `http://127.0.0.1:5173`. It preserves the
Emerald Graphite design and includes search analytics, ranked document
exploration, citation display, document previews, loading/error states, and
document browsing.

## Testing

Run the Python and lint checks from the project root:

```powershell
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```

Build the frontend:

```powershell
cd frontend
npm run build
```

Unit tests mock external LLM requests and do not require a running Ollama
service. Live Ollama availability is separate from the automated test suite.

## Performance and evaluation limitations

Runtime benchmarks distinguish cold model initialization, query embedding,
normalization, FAISS search, fusion, and API response time. Accuracy metrics
should not be reported without a valid relevance-judgment set. Citation
validation proves only that an ID belongs to the retrieved context; it does
not perform claim-level factual verification.
