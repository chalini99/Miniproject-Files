# Lexical Ranking Algorithms: TF-IDF and BM25 (`MINISEARCH AI`)

This document explains the Phase 5 classical lexical ranking algorithms implemented from scratch in `src/ranking/`.

> **Scope:** This document covers the Phase 5 lexical ranking components (TF-IDF and BM25). Semantic retrieval and Phase 8 hybrid fusion are implemented in the separate `src/semantic/` and `src/hybrid/` packages. LangGraph agentic orchestration and a Streamlit dashboard remain planned work.

---

## 1. What Is TF-IDF?

**TF-IDF** (Term Frequency–Inverse Document Frequency) is a classic Information Retrieval weighting scheme that estimates how important a query term is to a document relative to the entire corpus.

- **Term Frequency (`TF(t, d)`):** Measures how prominent term `t` is within document `d`, normalized by document length so longer documents do not automatically dominate purely by word count.
- **Inverse Document Frequency (`IDF(t)`):** Measures how informative or rare term `t` is across all `N` indexed documents.

### Why Common Terms Receive Lower IDF

Words that appear in almost every document (such as `subject` or `organization` in 20 Newsgroups headers) provide weak topic discrimination. Because `DF(t)` is large, `(N + 1) / (DF(t) + 1)` approaches `1`, pushing `log(...)` toward `0` and lowering `IDF(t)`. Rare, specific terms (`orbit`, `encryption`) have small `DF(t)` and therefore receive higher `IDF(t)`.

---

## 2. TF-IDF Formulas (`src/ranking/tfidf.py`)

Using Python's natural logarithm (`math.log`):

1. **Normalized Term Frequency:**
   $$\text{TF}(t, d) = \frac{f(t, d)}{\max(1, |d|)}$$
   where $f(t, d)$ is the frequency of term $t$ in document $d$ and $|d|$ is the indexed token count (`length`) of document $d$. Returns $0.0$ when $f(t, d) = 0$ or $|d| = 0$.

2. **Smoothed Inverse Document Frequency:**
   $$\text{IDF}(t) = \ln\left(\frac{N + 1}{\text{DF}(t) + 1}\right) + 1$$
   where $N$ is the total number of indexed documents and $\text{DF}(t)$ is the document frequency of term $t$. Returns $0.0$ when $N = 0$.

3. **Document-Term Weight:**
   $$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

4. **Multi-Term Query Score (over unique processed query terms $q$):**
   $$\text{Score}(d, q) = \sum_{t \in q} \text{TF-IDF}(t, d) \times \text{IDF}(t)$$
   Each unique query term receives query-term weight $\text{IDF}(t)$, multiplied by the document's $\text{TF-IDF}(t, d)$ weight.

---

## 3. What Is BM25? (`src/ranking/bm25.py`)

**Okapi BM25** (Best Matching 25) is a probabilistic relevance ranking function that improves upon linear TF-IDF in two key ways:

1. **Non-linear Term-Frequency Saturation (`k1`):** Repeating a word 10 times instead of 5 does *not* double relevance; marginal gain saturates asymptotically toward $k_1 + 1$.
2. **Tunable Document-Length Normalization (`b`):** Compares each document's length $|d|$ against the corpus average document length $\text{avgdl}$ so verbose documents are appropriately penalized without distorting short documents.

### BM25 Formulas

1. **BM25 IDF (non-negative Robertson–Sparck Jones smoothed variant):**
   $$\text{IDF}_{\text{BM25}}(t) = \ln\left(1 + \frac{N - \text{DF}(t) + 0.5}{\text{DF}(t) + 0.5}\right)$$

2. **BM25 Relevance Score:**
   $$\text{BM25}(d, q) = \sum_{t \in q} \text{IDF}_{\text{BM25}}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

### Parameters

| Parameter | Default | Role |
| :--- | :---: | :--- |
| `k1` | `1.5` | Controls TF saturation (`k1 >= 0`). Larger values increase sensitivity to repeated occurrences; `k1 = 0` treats matches as binary presence. |
| `b` | `0.75` | Controls length normalization (`0 <= b <= 1`). `b = 0` disables length normalization; `b = 1` applies full proportional length scaling against `avgdl`. |

---

## 4. Comparison: TF-IDF vs. BM25

| Property | TF-IDF (Normalized + Smoothed IDF) | BM25 (Okapi) |
| :--- | :--- | :--- |
| **TF Scaling** | Linear (`f(t,d) / |d|`) | Saturating (`f*(k1+1) / (f + k1*norm)`) |
| **Length Normalization** | Strict division by `|d|` | Tunable relative to `avgdl` via `b` |
| **IDF Formulation** | `log((N+1)/(DF+1)) + 1` | `log(1 + (N - DF + 0.5)/(DF + 0.5))` |
| **Query Weighting** | Multiplies document `TF-IDF` by query `IDF(t)` | Weighted per matched query term by `IDF_BM25(t)` |
| **Tunable Hyperparameters** | None | `k1` (`>= 0`) and `b` (`[0, 1]`) |
| **Sensitivity to Repeated Terms** | Grows linearly with `f(t, d)` | Diminishing returns as `f(t, d)` grows |

---

## 5. Integration with the Inverted Index & Time Complexity

```mermaid
flowchart LR
    Q["User Query"] --> QP["QueryProcessor (unique_terms)"]
    QP --> KS["KeywordSearchEngine (Postings Candidates: OR / AND)"]
    KS -->|"Candidate doc_ids"| SC["TFIDFScorer / BM25Scorer"]
    IDX["InvertedIndex (Custom HashMap)"] -->|"DF(t), f(t,d), |d|"| SC
    SC -->|"Sort (-score, doc_id)"| RR["RankingResult"]
```

- **No full-corpus scan per query:** Both scorers iterate only over postings lists returned by `InvertedIndex.get_postings(term)` (or the intersected `AND` candidates).
- **Time complexity:** Let $q$ be unique query terms, $df_i$ be document frequency of term $i$, and $R$ be the number of matched candidate documents:
  - Scoring + candidate accumulation: $O(\sum_{i=1}^{q} df_i)$ using custom `HashMap` lookups (`O(1)` average per posting for document length `|d|`).
  - Sorting ranked documents: $O(R \log R)$ with deterministic `(-score, doc_id)` ordering.

---

## 6. Worked Example on Small Artificial Documents

Suppose $N = 2$ documents:
- `doc_1`: `["python", "python", "search"]` ($|d_1| = 3$)
- `doc_2`: `["python", "index", "search", "bm25", "ranking", "system"]` ($|d_2| = 6$)
- $\text{avgdl} = (3 + 6) / 2 = 4.5$
- Query $q = \text{"python"}$ ($N = 2$, $\text{DF}(\text{"python"}) = 2$):

### TF-IDF Calculation

- $\text{IDF}(\text{"python"}) = \ln((2 + 1) / (2 + 1)) + 1 = \ln(1) + 1 = 1.0$
- `doc_1`: $\text{TF} = 2 / 3 \approx 0.6667$, $\text{TF-IDF} = 0.6667 \times 1.0 = 0.6667$, $\text{Score} = 0.6667 \times 1.0 = 0.6667$
- `doc_2`: $\text{TF} = 1 / 6 \approx 0.1667$, $\text{TF-IDF} = 0.1667 \times 1.0 = 0.1667$, $\text{Score} = 0.1667 \times 1.0 = 0.1667$

### BM25 Calculation (`k1 = 1.5`, `b = 0.75`)

- $\text{IDF}_{\text{BM25}}(\text{"python"}) = \ln(1 + (2 - 2 + 0.5) / (2 + 0.5)) = \ln(1.2) \approx 0.182322$
- `doc_1` (`|d|=3`, `f=2`): length norm $= 1 - 0.75 + 0.75 \times (3 / 4.5) = 0.75$; score $= 0.182322 \times \frac{2 \times 2.5}{2 + 1.5 \times 0.75} = 0.182322 \times \frac{5}{3.125} \approx 0.291714$
- `doc_2` (`|d|=6`, `f=1`): length norm $= 1 - 0.75 + 0.75 \times (6 / 4.5) = 1.25$; score $= 0.182322 \times \frac{1 \times 2.5}{1 + 1.5 \times 1.25} = 0.182322 \times \frac{2.5}{2.875} \approx 0.158541$

---

## 7. CLI Examples

```powershell
# Phase 4 unranked keyword search (default --ranking none)
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --mode AND

# TF-IDF ranked search
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --ranking tfidf --limit 5

# BM25 ranked search
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --ranking bm25 --limit 5

# BM25 ranked search restricted to AND-matching documents
.\.venv\Scripts\python.exe scripts\search_cli.py --query "space orbit" --mode AND --ranking bm25
```
