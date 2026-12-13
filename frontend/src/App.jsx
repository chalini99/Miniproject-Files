
import { useEffect, useState } from "react";
import {
  Activity,
  BrainCircuit,
  ChevronDown,
  Clock3,
  Database,
  FileText,
  Search,
  Sparkles,
  Zap,
  Layers3,
  Gauge,
} from "lucide-react";
import "./App.css";

const API_CANDIDATES = [
  "http://127.0.0.1:8000",
  "http://127.0.0.1:8001",
];

const modes = [
  { value: "hybrid", label: "Hybrid" },
  { value: "bm25", label: "BM25" },
  { value: "semantic", label: "Semantic" },
  { value: "weighted_hybrid", label: "Weighted Hybrid" },
];

function formatNumber(value, digits = 4) {
  return typeof value === "number" ? value.toFixed(digits) : "—";
}

function normalizeAnswerText(answer) {
  if (typeof answer !== "string") return "";
  return answer.replace(/\\r\\n/g, "\n").replace(/\\n/g, "\n");
}

function AnswerText({ answer, fallback }) {
  const text = normalizeAnswerText(answer);
  const paragraphs = text.split(/\n{2,}/).filter(Boolean);

  return (
    <div className={`answer-body ${fallback ? "answer-body-fallback" : ""}`}>
      {fallback && (
        <div className="fallback-notice">
          Raw document excerpts — not an AI-generated synthesis
        </div>
      )}
      {paragraphs.map((paragraph, paragraphIndex) => {
        const lines = paragraph.split("\n").filter((line) => line.trim());
        return (
          <div className="answer-paragraph" key={paragraphIndex}>
            {lines.map((line, lineIndex) => {
              const trimmed = line.trim();
              const bullet = /^[-*]\s+/.test(trimmed);
              const normalized = bullet ? trimmed.replace(/^[-*]\s+/, "") : trimmed;
              return (
                <p className={bullet ? "answer-bullet" : ""} key={lineIndex}>
                  {normalized}
                </p>
              );
            })}
          </div>
        );
      })}
    </div>
  );
}

function App() {
  const [apiBase, setApiBase] = useState(API_CANDIDATES[0]);
  const [workspace, setWorkspace] = useState("search");
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [topK, setTopK] = useState(5);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [apiOnline, setApiOnline] = useState(false);
  const [error, setError] = useState("");
  const [expanded, setExpanded] = useState(true);
  const [expandedDoc, setExpandedDoc] = useState(null);
  const [elapsed, setElapsed] = useState(null);
  const [documentItems, setDocumentItems] = useState([]);
  const [documentTotal, setDocumentTotal] = useState(0);
  const [documentSearch, setDocumentSearch] = useState("");
  const [selectedDocument, setSelectedDocument] = useState(null);
  const [documentLoading, setDocumentLoading] = useState(false);

  useEffect(() => {
    async function discoverApi() {
      for (const base of API_CANDIDATES) {
        try {
          const health = await fetch(`${base}/api/health`);
          const documents = await fetch(`${base}/api/documents?limit=1`);
          if (health.ok && documents.ok) {
            setApiBase(base);
            setApiOnline(true);
            return;
          }
        } catch {
          // Try the next local backend candidate.
        }
      }
      setApiBase(API_CANDIDATES[0]);
      setApiOnline(false);
    }

    discoverApi();
  }, []);

  useEffect(() => {
    if (workspace !== "documents") return;

    const timer = window.setTimeout(() => {
      setDocumentLoading(true);
      const params = new URLSearchParams({
        limit: "30",
        search: documentSearch,
      });
      fetch(`${apiBase}/api/documents?${params}`)
        .then((response) => {
          if (!response.ok) throw new Error("Unable to load documents.");
          return response.json();
        })
        .then((data) => {
          setDocumentItems(data.documents || []);
          setDocumentTotal(data.total || 0);
        })
        .catch((err) => setError(err.message))
        .finally(() => setDocumentLoading(false));
    }, 200);

    return () => window.clearTimeout(timer);
  }, [workspace, documentSearch, apiBase]);

  async function handleSearch(event) {
    event.preventDefault();

    if (!query.trim() || loading) return;

    setLoading(true);
    setError("");
    setResult(null);
    setElapsed(null);
    setExpandedDoc(null);

    const started = performance.now();

    try {
      const response = await fetch(`${apiBase}/api/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: query.trim(),
          mode,
          top_k: Number(topK),
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Search request failed.");
      }

      setResult(data);
      setElapsed(((performance.now() - started) / 1000).toFixed(2));
      setApiOnline(true);
    } catch (err) {
      setError(err.message || "Unable to connect to MINISEARCH AI.");
      setApiOnline(false);
    } finally {
      setLoading(false);
    }
  }

  const documents = result?.retrieved_documents || [];
  const timings = result?.timings || {};

  async function openDocument(docId) {
    try {
      const response = await fetch(
        `${apiBase}/api/documents/${encodeURIComponent(docId)}`
      );
      if (!response.ok) throw new Error("Unable to load document.");
      setSelectedDocument(await response.json());
    } catch (err) {
      setError(err.message || "Unable to load document.");
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><BrainCircuit size={23} /></div>
          <div>
            <div className="brand-name">MINISEARCH<span> AI</span></div>
            <div className="brand-caption">INTELLIGENT SEARCH ENGINE</div>
          </div>
        </div>

        <div className="side-label">WORKSPACE</div>

        <button
          type="button"
          className={`nav-item ${workspace === "search" ? "active" : ""}`}
          onClick={() => setWorkspace("search")}
        >
          <Search size={17} /> Search
        </button>
        <button
          type="button"
          className={`nav-item ${workspace === "documents" ? "active" : ""}`}
          onClick={() => setWorkspace("documents")}
        >
          <FileText size={17} /> Document retrieval
        </button>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-heading">
              <Activity size={16} /> SYSTEM STATUS
            </div>
            <div className="system-status">
              <span className={`status-dot ${apiOnline ? "online" : ""}`} />
              {apiOnline ? "API Connected" : "Checking API"}
            </div>
            <p>Local search infrastructure</p>
          </div>
          <div className="version">MINISEARCH AI · LOCAL EDITION</div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <span>/</span>{" "}
            {workspace === "documents" ? "Document retrieval" : "Search"}
          </div>
          <div className="top-status">
            <span className={`status-dot ${apiOnline ? "online" : ""}`} />
            {apiOnline ? "System operational" : "API disconnected"}
          </div>
        </header>

        <section className="content">
          {workspace === "documents" ? (
            <div className="document-browser">
              <div className="explorer-heading">
                <div>
                  <div className="eyebrow">DOCUMENT RETRIEVAL</div>
                  <h3>Knowledge base documents</h3>
                  <p>Browse original document content and metadata.</p>
                </div>
                <span className="document-count">{documentTotal} DOCUMENTS</span>
              </div>

              <div className="document-browser-search">
                <Search size={17} />
                <input
                  value={documentSearch}
                  onChange={(event) => setDocumentSearch(event.target.value)}
                  placeholder="Search document IDs, categories, or content..."
                />
              </div>

              {documentLoading ? (
                <div className="loading-panel">
                  <div className="loader" />
                  <strong>Loading documents...</strong>
                </div>
              ) : (
                <div className="document-browser-list">
                  {documentItems.map((document) => (
                    <button
                      type="button"
                      className="browser-document-card"
                      key={document.doc_id}
                      onClick={() => openDocument(document.doc_id)}
                    >
                      <div>
                        <strong>{document.doc_id}</strong>
                        <span>{document.category}</span>
                      </div>
                      <p>{document.preview}</p>
                      <span className="browser-document-length">
                        {document.text_length.toLocaleString()} characters
                      </span>
                    </button>
                  ))}
                </div>
              )}

              {selectedDocument && (
                <div className="document-reader">
                  <div className="document-reader-heading">
                    <div>
                      <strong>{selectedDocument.doc_id}</strong>
                      <span>{selectedDocument.category}</span>
                    </div>
                    <button type="button" onClick={() => setSelectedDocument(null)}>
                      Close
                    </button>
                  </div>
                  <p>{normalizeAnswerText(selectedDocument.text)}</p>
                </div>
              )}
            </div>
          ) : (
          <>
          <div className="hero">
            <div className="eyebrow">
              <Sparkles size={14} /> INTELLIGENT INFORMATION RETRIEVAL
            </div>
            <h1>Search beyond<br /><span>keywords.</span></h1>
            <p className="hero-description">
              Discover relevant knowledge with hybrid retrieval,
              semantic understanding and AI-powered answers.
            </p>
          </div>

          <form className="search-panel" onSubmit={handleSearch}>
            <label htmlFor="search-input">YOUR SEARCH QUERY</label>

            <div className="search-input-wrap">
              <Search size={20} />
              <input
                id="search-input"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Ask anything about your document collection..."
              />
              <button type="submit" disabled={loading || !query.trim()}>
                {loading ? "Searching..." : <><Search size={16} /> Search</>}
              </button>
            </div>

            <div className="search-options">
              <div className="option-group">
                <span>RETRIEVAL MODE</span>
                <div className="mode-options">
                  {modes.map((item) => (
                    <button
                      type="button"
                      key={item.value}
                      className={`mode-chip ${mode === item.value ? "selected" : ""}`}
                      onClick={() => setMode(item.value)}
                    >
                      {item.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="topk-control">
                <label htmlFor="top-k">RESULTS</label>
                <select
                  id="top-k"
                  value={topK}
                  onChange={(event) => setTopK(event.target.value)}
                >
                  {[3, 5, 10, 15, 20].map((n) => (
                    <option key={n} value={n}>{n}</option>
                  ))}
                </select>
              </div>
            </div>
          </form>

          {loading && (
            <div className="loading-panel">
              <div className="loader" />
              <div>
                <strong>Searching your knowledge base</strong>
                <p>Retrieving documents and preparing your answer...</p>
              </div>
            </div>
          )}

          {error && <div className="error-panel">{error}</div>}

          {result && (
            <section className="results-section">
              <div className="results-heading">
                <div>
                  <div className="eyebrow">SEARCH RESULTS</div>
                  <h2>Your search results</h2>
                </div>
                <div className="result-meta">
                  <span><Clock3 size={14} /> {elapsed}s total request</span>
                  <span>{result.mode.replaceAll("_", " ")}</span>
                </div>
              </div>

              {/* Retrieval analytics */}
              <div className="analytics-grid">
                <div className="analytics-card">
                  <div className="analytics-label">
                    <Database size={16} /> CANDIDATES
                  </div>
                  <strong>{result.total_candidates ?? 0}</strong>
                  <span>Documents considered</span>
                </div>

                <div className="analytics-card">
                  <div className="analytics-label">
                    <Layers3 size={16} /> RESULTS
                  </div>
                  <strong>{documents.length}</strong>
                  <span>Ranked documents</span>
                </div>

                <div className="analytics-card">
                  <div className="analytics-label">
                    <Gauge size={16} /> SEARCH TIME
                  </div>
                  <strong>{formatNumber(timings.total_ms, 2)} ms</strong>
                  <span>Retrieval execution</span>
                </div>

                <div className="analytics-card">
                  <div className="analytics-label">
                    <Clock3 size={16} /> API REQUEST
                  </div>
                  <strong>{elapsed ?? "—"} s</strong>
                  <span>End-to-end response</span>
                </div>
              </div>

              {/* Timing breakdown */}
              <div className="timing-card">
                <div className="section-heading">
                  <Activity size={17} />
                  <strong>Retrieval performance</strong>
                </div>

                {[
                  ["BM25 retrieval", timings.bm25_ms],
                  ["Semantic retrieval", timings.semantic_ms],
                  ["Query embedding", timings.semantic_embedding_ms],
                  ["Embedding normalization", timings.semantic_normalization_ms],
                  ["FAISS vector search", timings.semantic_faiss_ms],
                  ["Model initialization", timings.semantic_model_initialization_ms],
                  ["RRF fusion", timings.fusion_ms],
                  ["Prompt preparation", timings.prompt_preparation_ms],
                  ["Ollama generation", timings.generation_ms],
                  ["Citation retry", timings.retry_ms],
                ].map(([label, value]) => (
                  <div className="timing-row" key={label}>
                    <span>{label}</span>
                    <strong>{formatNumber(value, 2)} ms</strong>
                  </div>
                ))}
              </div>

              {/* AI answer */}
              <div className="answer-card">
                <div className="answer-title">
                  <div className="answer-icon"><Sparkles size={18} /></div>
                  <div>
                    <strong>MINISEARCH AI Answer</strong>
                    <p>Source-grounded response</p>
                  </div>
                  <span className="answer-tag">
                    {result.abstained
                      ? "INSUFFICIENT EVIDENCE"
                      : result.fallback_used
                        ? "SOURCE EXCERPTS"
                        : "RESPONSE"}
                  </span>
                </div>
                {result.generation_error && (
                  <div className="generation-error">
                    AI generation failed. Source fallback is shown.
                    {result.generation_error_type
                      ? ` (${result.generation_error_type})`
                      : ""}
                    {result.reason ? ` ${result.reason}` : ""}
                  </div>
                )}
                {result.citation_validation_error && !result.generation_error && (
                  <div className="fallback-notice">
                    Citation validation failed. Source fallback is shown.
                    {result.reason ? ` ${result.reason}` : ""}
                  </div>
                )}
                <AnswerText
                  answer={result.answer}
                  fallback={Boolean(result.fallback_used)}
                />
              </div>

              {/* Document explorer */}
              <div className="document-explorer">
                <div className="explorer-heading">
                  <div>
                    <div className="eyebrow">RETRIEVAL EXPLORER</div>
                    <h3>Ranked documents</h3>
                    <p>Explore the documents selected by the retrieval engine.</p>
                  </div>
                  <span className="document-count">{documents.length} RESULTS</span>
                </div>

                {documents.length > 0 ? (
                  <div className="document-list">
                    {documents.map((doc) => {
                      const isExpanded = expandedDoc === doc.doc_id;

                      return (
                        <div className="document-card" key={doc.doc_id}>
                          <button
                            type="button"
                            className="document-main"
                            onClick={() =>
                              setExpandedDoc(isExpanded ? null : doc.doc_id)
                            }
                          >
                            <div className="rank-number">
                              #{doc.final_rank}
                            </div>

                            <div className="document-info">
                              <strong>{doc.doc_id}</strong>
                              <span>{doc.category || "Unknown category"}</span>
                              <div className="retrieval-tags">
                                {(doc.retrieved_by || []).map((method) => (
                                  <span key={method}>{method}</span>
                                ))}
                              </div>
                            </div>

                            <div className="document-score">
                              <strong>{formatNumber(doc.final_score, 6)}</strong>
                              <span>FINAL RRF SCORE</span>
                            </div>

                            <ChevronDown
                              size={18}
                              className={isExpanded ? "rotated" : ""}
                            />
                          </button>

                          {isExpanded && (
                            <div className="document-details">
                              <div className="score-grid">
                                <div>
                                  <span>BM25 rank</span>
                                  <strong>{doc.bm25_rank ?? "—"}</strong>
                                </div>
                                <div>
                                  <span>BM25 score</span>
                                  <strong>{formatNumber(doc.bm25_score, 6)}</strong>
                                </div>
                                <div>
                                  <span>Semantic rank</span>
                                  <strong>{doc.semantic_rank ?? "—"}</strong>
                                </div>
                                <div>
                                  <span>Semantic similarity</span>
                                  <strong>{formatNumber(doc.semantic_similarity, 6)}</strong>
                                </div>
                              </div>

                              <div className="contribution-heading">
                                Ranking contributions
                              </div>

                              {(doc.contributions || []).length > 0 ? (
                                doc.contributions.map((contribution, index) => (
                                  <div
                                    className="contribution-row"
                                    key={`${contribution.method}-${index}`}
                                  >
                                    <strong>{contribution.method}</strong>
                                    <span>Rank: {contribution.rank ?? "—"}</span>
                                    <span>Weight: {formatNumber(contribution.weight, 3)}</span>
                                    <span>
                                      Contribution: {formatNumber(
                                        contribution.weighted_contribution,
                                        6
                                      )}
                                    </span>
                                  </div>
                                ))
                              ) : (
                                <p className="empty-sources">
                                  No contribution details available.
                                </p>
                              )}
                              {doc.preview && (
                                <div className="document-preview">
                                  <div className="preview-heading">Document preview</div>
                                  <p>{normalizeAnswerText(doc.preview)}</p>
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <p className="empty-sources">No retrieved documents found.</p>
                )}
              </div>

              {/* Verified citations */}
              <div className="sources-card">
                <button
                  className="sources-heading"
                  type="button"
                  onClick={() => setExpanded(!expanded)}
                >
                  <span>
                    <FileText size={17} />
                    Verified citations ({result.citations?.length || 0})
                  </span>
                  <ChevronDown
                    className={expanded ? "rotated" : ""}
                    size={18}
                  />
                </button>

                {expanded && (
                  <div className="source-list">
                    {(result.citations || []).map((citation) => (
                      <div className="source-item" key={citation.doc_id}>
                        <div className="source-file">
                          <FileText size={17} />
                        </div>
                        <div className="source-info">
                          <strong>{citation.doc_id}</strong>
                          <span>{citation.category}</span>
                        </div>
                        <span className="source-reference">CITED SOURCE</span>
                      </div>
                    ))}

                    {!result.citations?.length && (
                      <p className="empty-sources">
                        No verified citations were returned.
                      </p>
                    )}
                  </div>
                )}
              </div>
            </section>
          )}

          {!result && !loading && !error && (
            <div className="welcome-panel">
              <div className="welcome-icon"><Zap size={20} /></div>
              <h3>Your knowledge base is ready to explore.</h3>
              <p>
                Enter a question above to retrieve documents and generate an answer.
              </p>
              <button
                type="button"
                className="example-query"
                onClick={() =>
                  setQuery("What are the applications of computer graphics?")
                }
              >
                Try: What are the applications of computer graphics? <span>↗</span>
              </button>
            </div>
          )}

          <footer>
            MINISEARCH AI <span>·</span> Powered by hybrid retrieval, FAISS,
            LangGraph and Ollama
          </footer>
          </>
          )}
        </section>
      </main>
    </div>
  );
}

export default App;
