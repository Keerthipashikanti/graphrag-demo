import { useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";

const API_BASE = "http://localhost:8000";

type HealthResponse = {
  status: "ok" | "degraded";
  timestamp: string;
  services: Record<string, boolean>;
};

type PipelineStatus = {
  state: "idle" | "running" | "complete" | "error";
  progress: string[];
  result: Record<string, unknown> | null;
  error: string | null;
};

type ChunksIndex = {
  total_chunks?: number;
  total_hierarchy?: number;
  documents?: Array<{
    doc_id?: string;
    chunks?: number;
    cached?: boolean;
    error?: string;
  }>;
};

type DocChunksResponse = {
  doc_id?: string;
  chunks?: Array<{
    chunk_id?: string;
    section?: string;
    heading?: string;
    text?: string;
  }>;
};

type QueryMode = "vector" | "graph" | "hybrid";

type QueryResult = {
  mode: string;
  answer: string;
  chunks_used: Array<{
    chunk_id?: string;
    doc_id?: string;
    section?: string;
    heading?: string;
    score?: number;
  }>;
  debug: Record<string, unknown>;
  latency_ms: number;
};

type HistoryItem = { query: string; mode: string; latency_ms: number };

type GraphStats = {
  vertex_count?: number;
  total_vertex_count?: number;
  edge_count?: number;
  community_count?: number;
  error?: string;
};

type EntityLinkingDebug = {
  query: string;
  total_graph_nodes: number;
  matched_aliases: Record<string, string>;
  seed_nodes: string[];
  sample_nodes: string[];
};

type GraphSampleDebug = {
  vertex_count: number;
  edge_count: number;
  vertices: Array<{ name?: string; entity_type?: string; doc_id?: string }>;
  edges_sample: Array<{
    src?: string;
    rel?: string;
    tgt?: string;
    doc_id?: string;
  }>;
};

const MULTI_DOC_BG = ["#fef9c3", "#dbeafe", "#dcfce7", "#fce7f3", "#ffedd5"];

function App() {
  const [loading, setLoading] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [chunksIndex, setChunksIndex] = useState<ChunksIndex | null>(null);
  const [chunksListError, setChunksListError] = useState<string | null>(null);

  const [pipelineStatus, setPipelineStatus] = useState<PipelineStatus | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const [expandedChunks, setExpandedChunks] = useState(false);
  const [previewByDoc, setPreviewByDoc] = useState<
    Record<string, DocChunksResponse | "loading" | null>
  >({});

  const [queryText, setQueryText] = useState("");
  const [queryMode, setQueryMode] = useState<QueryMode>("vector");
  const [topK, setTopK] = useState(5);
  const [graphHops, setGraphHops] = useState(2);
  const [filterDocId, setFilterDocId] = useState("");
  const [queryLoading, setQueryLoading] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [queryResult, setQueryResult] = useState<QueryResult | null>(null);
  const [queryHistory, setQueryHistory] = useState<HistoryItem[]>([]);

  const [graphStats, setGraphStats] = useState<GraphStats | null>(null);
  const [graphStatsError, setGraphStatsError] = useState<string | null>(null);
  const [showGraphDebug, setShowGraphDebug] = useState(false);
  const [debugQuery, setDebugQuery] = useState("");
  const [entityDebug, setEntityDebug] = useState<EntityLinkingDebug | null>(null);
  const [entityDebugError, setEntityDebugError] = useState<string | null>(null);
  const [graphSample, setGraphSample] = useState<GraphSampleDebug | null>(null);
  const [graphSampleError, setGraphSampleError] = useState<string | null>(null);

  const logEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const fetchHealth = async () => {
      try {
        const response = await axios.get<HealthResponse>(`${API_BASE}/api/health`);
        setHealth(response.data);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Unknown error");
      } finally {
        setLoading(false);
      }
    };
    fetchHealth();
  }, []);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [pipelineStatus?.progress]);

  const serviceEntries = useMemo(
    () => Object.entries(health?.services ?? {}),
    [health?.services],
  );

  const dotColor = (state: "checking" | "healthy" | "unavailable") => {
    if (state === "healthy") return "#22c55e";
    if (state === "unavailable") return "#ef4444";
    return "#eab308";
  };

  const badgeColor = (state: string) => {
    switch (state) {
      case "running":
        return "#eab308";
      case "complete":
        return "#22c55e";
      case "error":
        return "#ef4444";
      default:
        return "#6b7280";
    }
  };

  const fetchGraphStats = async () => {
    setGraphStatsError(null);
    try {
      const res = await axios.get<GraphStats>(`${API_BASE}/api/ingest/graph-stats`);
      setGraphStats(res.data);
    } catch (e) {
      setGraphStatsError(e instanceof Error ? e.message : "Failed to load graph stats");
    }
  };

  const fetchChunksList = async () => {
    setChunksListError(null);
    try {
      const res = await axios.get<ChunksIndex>(`${API_BASE}/api/ingest/chunks`);
      setChunksIndex(res.data);
    } catch (e) {
      setChunksListError(e instanceof Error ? e.message : "Failed to list chunks");
    }
  };

  const pollStatus = async () => {
    try {
      const res = await axios.get<PipelineStatus>(`${API_BASE}/api/ingest/status`);
      setPipelineStatus(res.data);
      if (res.data.state === "complete" || res.data.state === "error") {
        if (pollRef.current) {
          clearInterval(pollRef.current);
          pollRef.current = null;
        }
        void fetchChunksList();
      }
    } catch (e) {
      setIngestError(e instanceof Error ? e.message : "Status poll failed");
    }
  };

  const runIngestion = async () => {
    setIngestError(null);
    setPipelineStatus(null);
    try {
      await axios.post(`${API_BASE}/api/ingest/`, {
        source: "local",
        force_reprocess: false,
      });
      await pollStatus();
      if (pollRef.current) clearInterval(pollRef.current);
      pollRef.current = setInterval(pollStatus, 2000);
    } catch (e: unknown) {
      if (axios.isAxiosError(e) && e.response?.status === 409) {
        setIngestError(
          typeof e.response.data?.detail === "string"
            ? e.response.data.detail
            : "Pipeline already running",
        );
        if (!pollRef.current) pollRef.current = setInterval(pollStatus, 2000);
      } else {
        setIngestError(e instanceof Error ? e.message : "Failed to start ingest");
      }
    }
  };

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  useEffect(() => {
    void fetchChunksList();
  }, []);

  const loadPreview = async (docId: string) => {
    setPreviewByDoc((prev) => ({ ...prev, [docId]: "loading" }));
    try {
      const res = await axios.get<DocChunksResponse>(
        `${API_BASE}/api/ingest/chunks/${encodeURIComponent(docId)}?omit_embeddings=true`,
      );
      setPreviewByDoc((prev) => ({ ...prev, [docId]: res.data }));
    } catch {
      setPreviewByDoc((prev) => ({ ...prev, [docId]: null }));
    }
  };

  const docsForTable = chunksIndex?.documents ?? [];

  const runQuery = async () => {
    const q = queryText.trim();
    if (!q) return;
    setQueryLoading(true);
    setQueryError(null);
    setQueryResult(null);
    try {
      let path = "/api/query/vector";
      if (queryMode === "graph") path = "/api/query/graph";
      if (queryMode === "hybrid") path = "/api/query/hybrid";

      const body =
        queryMode === "vector"
          ? { query: q, top_k: topK, filter_doc_id: filterDocId || null, use_hybrid: false }
          : {
              query: q,
              top_k: topK,
              filter_doc_id: filterDocId || null,
              use_hybrid: false,
              hops: graphHops,
            };

      const res = await axios.post<QueryResult>(`${API_BASE}${path}`, body);
      setQueryResult(res.data);
      setQueryHistory((prev) => {
        const next: HistoryItem = {
          query: q,
          mode: res.data.mode,
          latency_ms: res.data.latency_ms,
        };
        return [next, ...prev.filter((h) => h.query !== q || h.mode !== next.mode)].slice(0, 5);
      });
    } catch (e: unknown) {
      if (axios.isAxiosError(e)) {
        const d = e.response?.data;
        const detail =
          typeof d === "object" && d && "detail" in d
            ? String((d as { detail: unknown }).detail)
            : e.message;
        setQueryError(detail);
      } else {
        setQueryError(e instanceof Error ? e.message : "Query failed");
      }
    } finally {
      setQueryLoading(false);
    }
  };

  const testEntityLinking = async () => {
    const q = debugQuery.trim();
    if (!q) return;
    setEntityDebugError(null);
    setEntityDebug(null);
    try {
      const res = await axios.post<EntityLinkingDebug>(
        `${API_BASE}/api/query/debug/entity-linking`,
        { query: q },
      );
      setEntityDebug(res.data);
    } catch (e) {
      setEntityDebugError(e instanceof Error ? e.message : "Failed to test entity linking");
    }
  };

  const loadGraphSample = async () => {
    setGraphSampleError(null);
    setGraphSample(null);
    try {
      const res = await axios.get<GraphSampleDebug>(`${API_BASE}/api/query/debug/graph-sample`);
      setGraphSample(res.data);
    } catch (e) {
      setGraphSampleError(e instanceof Error ? e.message : "Failed to load graph sample");
    }
  };

  return (
    <div style={{ fontFamily: "Arial, sans-serif", maxWidth: 900, margin: "2rem auto" }}>
      <h1>GraphRAG Explorer</h1>
      <p>Backend health dashboard</p>

      <div style={{ border: "1px solid #ddd", borderRadius: 8, padding: "1rem" }}>
        {loading && <p>Checking backend health...</p>}
        {!loading && error && <p style={{ color: "#ef4444" }}>Health check failed: {error}</p>}
        {!loading && !error && (
          <div style={{ display: "grid", gap: "0.5rem" }}>
            {serviceEntries.map(([name, isHealthy]) => (
              <div key={name} style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <span
                  style={{
                    width: 10,
                    height: 10,
                    borderRadius: "50%",
                    display: "inline-block",
                    backgroundColor: dotColor(isHealthy ? "healthy" : "unavailable"),
                  }}
                />
                <span>
                  {name}: {isHealthy ? "healthy" : "unavailable"}
                </span>
              </div>
            ))}
          </div>
        )}
        {loading && (
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <span
              style={{
                width: 10,
                height: 10,
                borderRadius: "50%",
                display: "inline-block",
                backgroundColor: dotColor("checking"),
              }}
            />
            <span>checking</span>
          </div>
        )}
      </div>

      <h2 style={{ marginTop: "1.5rem" }}>Raw Response (health)</h2>
      <pre
        style={{
          background: "#111827",
          color: "#f9fafb",
          padding: "1rem",
          borderRadius: 8,
          overflowX: "auto",
        }}
      >
        {JSON.stringify(health ?? { error: error ?? "checking" }, null, 2)}
      </pre>

      <h2 style={{ marginTop: "2rem" }}>Ingestion</h2>
      <p style={{ color: "#4b5563", fontSize: "0.95rem" }}>
               Put <code>.pdf</code> (recommended), <code>.docx</code>, or <code>.txt</code> in{" "}
        <code>GraphRAG/docs/</code> (next to <code>graphrag-explorer/</code>) or set{" "}
        <code>LOCAL_DOCS_DIR</code>. Subfolders are scanned. Outputs: <code>backend/chunks/</code>.
      </p>
      <div
        style={{
          border: "1px solid #ddd",
          borderRadius: 8,
          padding: "1rem",
          display: "grid",
          gap: "1rem",
        }}
      >
        <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
          <button type="button" onClick={() => void fetchChunksList()}>
            List documents (chunks index)
          </button>
          <button type="button" onClick={() => void runIngestion()}>
            Run ingestion pipeline
          </button>
          <button type="button" onClick={() => void fetchGraphStats()}>
            Refresh graph stats
          </button>
          <span
            style={{
              padding: "0.25rem 0.6rem",
              borderRadius: 6,
              backgroundColor: badgeColor(pipelineStatus?.state ?? "idle"),
              color: "#fff",
              fontSize: "0.85rem",
              fontWeight: 600,
            }}
          >
            {pipelineStatus?.state ?? "idle"}
          </span>
        </div>

        {graphStatsError && (
          <p style={{ color: "#ef4444", margin: 0, fontSize: "0.9rem" }}>{graphStatsError}</p>
        )}
        {graphStats && (
          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))",
              gap: "0.75rem",
            }}
          >
            {(
              [
                ["Entity vertices", graphStats.vertex_count ?? "—"],
                ["All vertices", graphStats.total_vertex_count ?? "—"],
                ["Edges", graphStats.edge_count ?? "—"],
                ["Communities", graphStats.community_count ?? "—"],
              ] as const
            ).map(([label, val]) => (
              <div
                key={label}
                style={{
                  border: "1px solid #e5e7eb",
                  borderRadius: 8,
                  padding: "0.75rem",
                  textAlign: "center",
                  background: "#fafafa",
                }}
              >
                <div style={{ fontSize: "0.75rem", color: "#6b7280", fontWeight: 600 }}>{label}</div>
                <div style={{ fontSize: "1.35rem", fontWeight: 700, marginTop: "0.25rem" }}>{val}</div>
              </div>
            ))}
          </div>
        )}
        {graphStats?.error && (
          <p style={{ color: "#b45309", margin: 0, fontSize: "0.85rem" }}>
            Cosmos stats note: {graphStats.error}
          </p>
        )}

        {ingestError && <p style={{ color: "#ef4444", margin: 0 }}>{ingestError}</p>}
        {chunksListError && (
          <p style={{ color: "#ef4444", margin: 0 }}>{chunksListError}</p>
        )}

        {pipelineStatus && (
          <div>
            <h3 style={{ margin: "0 0 0.5rem" }}>Pipeline log</h3>
            <div
              style={{
                border: "1px solid #ccc",
                borderRadius: 6,
                height: 200,
                overflowY: "auto",
                padding: "0.5rem",
                fontFamily: "monospace",
                fontSize: "0.8rem",
                background: "#f9fafb",
              }}
            >
              {(pipelineStatus.progress ?? []).map((line, i) => (
                <div key={`${i}-${line.slice(0, 24)}`}>{line}</div>
              ))}
              <div ref={logEndRef} />
            </div>
            {pipelineStatus.state === "complete" && pipelineStatus.result && (
              <pre
                style={{
                  marginTop: "0.75rem",
                  background: "#ecfdf5",
                  padding: "0.75rem",
                  borderRadius: 6,
                  overflowX: "auto",
                }}
              >
                {JSON.stringify(pipelineStatus.result, null, 2)}
              </pre>
            )}
            {pipelineStatus.state === "error" && pipelineStatus.error && (
              <p style={{ color: "#ef4444", marginTop: "0.75rem" }}>
                {pipelineStatus.error}
              </p>
            )}
          </div>
        )}

        <div>
          <h3 style={{ margin: "0 0 0.5rem" }}>Chunks index</h3>
          {chunksIndex && (
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.9rem" }}>
              <thead>
                <tr style={{ textAlign: "left", borderBottom: "1px solid #ccc" }}>
                  <th style={{ padding: "0.35rem" }}>doc_id</th>
                  <th style={{ padding: "0.35rem" }}>chunks</th>
                  <th style={{ padding: "0.35rem" }}>notes</th>
                </tr>
              </thead>
              <tbody>
                {(chunksIndex.documents ?? []).map((d) => (
                  <tr key={String(d.doc_id)} style={{ borderBottom: "1px solid #eee" }}>
                    <td style={{ padding: "0.35rem" }}>{d.doc_id}</td>
                    <td style={{ padding: "0.35rem" }}>{d.chunks ?? "—"}</td>
                    <td style={{ padding: "0.35rem" }}>
                      {d.cached ? "cached" : ""}
                      {d.error ? d.error : ""}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {chunksIndex && typeof chunksIndex.total_chunks === "number" && (
            <p style={{ marginTop: "0.5rem", fontSize: "0.9rem" }}>
              Total chunks: {chunksIndex.total_chunks}
            </p>
          )}
        </div>

        <div>
          <button
            type="button"
            onClick={() => setExpandedChunks((e) => !e)}
            style={{ marginBottom: "0.5rem" }}
          >
            {expandedChunks ? "Hide" : "Show"} View chunks (per document)
          </button>
          {expandedChunks && (
            <div style={{ display: "grid", gap: "0.75rem" }}>
              {(docsForTable.length ? docsForTable : []).map((d) => {
                const id = String(d.doc_id ?? "");
                const prev = previewByDoc[id];
                return (
                  <div
                    key={id}
                    style={{
                      border: "1px solid #e5e7eb",
                      borderRadius: 6,
                      padding: "0.75rem",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: "0.75rem" }}>
                      <strong>{id}</strong>
                      <span style={{ color: "#6b7280" }}>{d.chunks ?? 0} chunks</span>
                      <button type="button" onClick={() => void loadPreview(id)}>
                        Preview
                      </button>
                    </div>
                    {prev === "loading" && <p style={{ margin: "0.5rem 0 0" }}>Loading…</p>}
                    {prev && prev !== "loading" && prev.chunks && (
                      <div
                        style={{
                          marginTop: "0.5rem",
                          fontSize: "0.85rem",
                          fontFamily: "monospace",
                          background: "#f3f4f6",
                          padding: "0.5rem",
                          borderRadius: 4,
                        }}
                      >
                        {prev.chunks.slice(0, 3).map((c, idx) => (
                          <div
                            key={c.chunk_id ?? `chunk-${idx}`}
                            style={{
                              marginBottom: "0.5rem",
                              paddingBottom: "0.5rem",
                              borderBottom: "1px solid #d1d5db",
                            }}
                          >
                            <div>
                              <strong>{c.chunk_id}</strong> | section {c.section} |{" "}
                              {c.heading}
                            </div>
                            <div style={{ marginTop: "0.25rem", color: "#374151" }}>
                              {(c.text ?? "").slice(0, 200)}
                              {(c.text ?? "").length > 200 ? "…" : ""}
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                    {prev === null && (
                      <p style={{ color: "#ef4444", margin: "0.5rem 0 0" }}>
                        Could not load preview.
                      </p>
                    )}
                  </div>
                );
              })}
              {expandedChunks && !docsForTable.length && (
                <p style={{ color: "#6b7280" }}>Run “List documents” or ingest first.</p>
              )}
            </div>
          )}
        </div>
      </div>

      <h2 style={{ marginTop: "2rem" }}>Query</h2>
      <div
        style={{
          border: "1px solid #ddd",
          borderRadius: 8,
          padding: "1rem",
          display: "grid",
          gap: "1rem",
        }}
      >
        <input
          type="text"
          value={queryText}
          onChange={(e) => setQueryText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") void runQuery();
          }}
          placeholder="Ask a question about the documents..."
          style={{
            width: "100%",
            padding: "0.5rem 0.65rem",
            fontSize: "1rem",
            boxSizing: "border-box",
          }}
        />

        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", alignItems: "center" }}>
          <span style={{ fontSize: "0.9rem", color: "#4b5563" }}>Mode:</span>
          <button
            type="button"
            onClick={() => setQueryMode("vector")}
            style={{
              fontWeight: queryMode === "vector" ? 700 : 400,
              border: queryMode === "vector" ? "2px solid #2563eb" : "1px solid #ccc",
            }}
          >
            Vector Search
          </button>
          <button
            type="button"
            onClick={() => setQueryMode("graph")}
            style={{
              fontWeight: queryMode === "graph" ? 700 : 400,
              border: queryMode === "graph" ? "2px solid #2563eb" : "1px solid #ccc",
            }}
          >
            Graph RAG
          </button>
          <button
            type="button"
            onClick={() => setQueryMode("hybrid")}
            style={{
              fontWeight: queryMode === "hybrid" ? 700 : 400,
              border: queryMode === "hybrid" ? "2px solid #2563eb" : "1px solid #ccc",
            }}
          >
            Hybrid
          </button>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem", alignItems: "center" }}>
          <label style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <span>Chunks to retrieve</span>
            <input
              type="number"
              min={1}
              max={50}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value) || 5)}
              style={{ width: 64 }}
            />
          </label>
          {(queryMode === "graph" || queryMode === "hybrid") && (
            <label style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
              <span title="How many edge steps to expand from each seed entity in Cosmos">
                Graph hops
              </span>
              <input
                type="number"
                min={1}
                max={6}
                value={graphHops}
                onChange={(e) => {
                  const n = Number(e.target.value);
                  setGraphHops(Number.isFinite(n) ? Math.min(6, Math.max(1, Math.round(n))) : 2);
                }}
                style={{ width: 56 }}
              />
            </label>
          )}
          <label style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <span>Filter by document</span>
            <select
              value={filterDocId}
              onChange={(e) => setFilterDocId(e.target.value)}
              style={{ minWidth: 200 }}
            >
              <option value="">All Documents</option>
              {docsForTable.map((d) => (
                <option key={String(d.doc_id)} value={String(d.doc_id ?? "")}>
                  {d.doc_id}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div>
          <button type="button" onClick={() => void runQuery()} disabled={queryLoading}>
            {queryLoading ? "Searching…" : "Run query"}
          </button>
          {queryLoading && (
            <span style={{ marginLeft: "0.75rem", color: "#6b7280" }}>Loading…</span>
          )}
        </div>

        {queryError && <p style={{ color: "#ef4444", margin: 0 }}>{queryError}</p>}

        {queryResult && (
          <div
            style={{
              border: "1px solid #e5e7eb",
              borderRadius: 8,
              overflow: "hidden",
            }}
          >
            <div style={{ padding: "0.75rem 1rem", background: "#f9fafb", fontWeight: 700 }}>
              ANSWER
            </div>
            <div style={{ padding: "1rem", whiteSpace: "pre-wrap" }}>{queryResult.answer}</div>

            {queryResult.mode === "graph" && (
              <div style={{ borderTop: "1px solid #e5e7eb" }}>
                <div
                  style={{
                    padding: "0.75rem 1rem",
                    background: "#f0fdf4",
                    fontWeight: 700,
                  }}
                >
                  GRAPH TRAVERSAL
                </div>
                <div style={{ padding: "1rem", fontSize: "0.9rem" }}>
                  <div>
                    <strong>Hops:</strong> {String(queryResult.debug?.hops ?? "—")}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Seed nodes:</strong>{" "}
                    {Array.isArray(queryResult.debug?.seed_nodes)
                      ? (queryResult.debug.seed_nodes as string[]).join(", ")
                      : "—"}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Triples found:</strong> {String(queryResult.debug?.triples_found ?? "—")}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Communities matched:</strong>{" "}
                    {String(queryResult.debug?.communities_matched ?? "—")}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Entities in subgraph:</strong>{" "}
                    {String(queryResult.debug?.entities_in_subgraph ?? "—")}
                  </div>
                </div>
              </div>
            )}

            {queryResult.mode === "hybrid" && (
              <div style={{ borderTop: "1px solid #e5e7eb" }}>
                <div
                  style={{
                    padding: "0.75rem 1rem",
                    background: "#eff6ff",
                    fontWeight: 700,
                  }}
                >
                  GRAPH (Hybrid)
                </div>
                <div style={{ padding: "1rem", fontSize: "0.9rem" }}>
                  <div>
                    <strong>Hops:</strong> {String(queryResult.debug?.graph_hops ?? "—")}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Seed nodes:</strong>{" "}
                    {Array.isArray(queryResult.debug?.graph_seed_nodes)
                      ? (queryResult.debug.graph_seed_nodes as string[]).join(", ")
                      : "—"}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Triples found:</strong>{" "}
                    {String(queryResult.debug?.graph_triples_found ?? "—")}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Communities matched:</strong>{" "}
                    {String(queryResult.debug?.communities_matched ?? "—")}
                  </div>
                </div>
              </div>
            )}

            <div
              style={{
                padding: "0.75rem 1rem",
                background: "#f9fafb",
                fontWeight: 700,
                borderTop: "1px solid #e5e7eb",
              }}
            >
              SOURCES ({queryResult.chunks_used.length} chunks used)
            </div>
            <div style={{ padding: "1rem", display: "grid", gap: "0.75rem" }}>
              {(() => {
                const docs = [
                  ...new Set(
                    queryResult.chunks_used.map((c) => c.doc_id).filter(Boolean) as string[],
                  ),
                ];
                const multiDoc =
                  (queryResult.mode === "graph" || queryResult.mode === "hybrid") &&
                  docs.length > 1;
                const docColor = (doc: string | undefined) => {
                  if (!multiDoc || !doc) return undefined;
                  const idx = docs.indexOf(doc);
                  return MULTI_DOC_BG[idx % MULTI_DOC_BG.length];
                };
                return queryResult.chunks_used.map((c, i) => (
                  <div
                    key={`${c.chunk_id ?? i}`}
                    style={{
                      borderBottom:
                        i < queryResult.chunks_used.length - 1 ? "1px solid #eee" : undefined,
                      paddingBottom: "0.75rem",
                      padding: "0.65rem",
                      borderRadius: 6,
                      backgroundColor: docColor(c.doc_id),
                    }}
                  >
                    <div style={{ fontSize: "0.9rem" }}>
                      [{c.doc_id}] Section {c.section}
                    </div>
                    <div style={{ fontWeight: 600 }}>{c.heading}</div>
                    <div style={{ fontSize: "0.85rem", color: "#6b7280" }}>
                      Score: {c.score ?? "—"}
                    </div>
                  </div>
                ));
              })()}
              {queryResult.chunks_used.length === 0 && (
                <p style={{ margin: 0, color: "#6b7280" }}>No chunk sources.</p>
              )}
            </div>

            <details style={{ borderTop: "1px solid #e5e7eb" }}>
              <summary
                style={{
                  padding: "0.75rem 1rem",
                  cursor: "pointer",
                  fontWeight: 700,
                  background: "#f9fafb",
                }}
              >
                DEBUG INFO
              </summary>
              <div style={{ padding: "1rem", fontFamily: "monospace", fontSize: "0.8rem" }}>
                <pre style={{ margin: 0, whiteSpace: "pre-wrap" }}>
                  {JSON.stringify(queryResult.debug, null, 2)}
                </pre>
                <p style={{ margin: "0.75rem 0 0" }}>Latency: {queryResult.latency_ms}ms</p>
              </div>
            </details>
          </div>
        )}

        {queryHistory.length > 0 && (
          <div>
            <h3 style={{ margin: "0 0 0.5rem", fontSize: "1rem" }}>Recent queries</h3>
            <ul style={{ margin: 0, paddingLeft: "1.1rem", fontSize: "0.9rem" }}>
              {queryHistory.map((h, idx) => (
                <li key={`${idx}-${h.query}`}>
                  <button
                    type="button"
                    onClick={() => {
                      setQueryText(h.query);
                      setQueryMode(
                        h.mode === "graph"
                          ? "graph"
                          : h.mode === "hybrid" || h.mode === "hybrid-keyword"
                            ? "hybrid"
                            : "vector",
                      );
                    }}
                    style={{
                      background: "none",
                      border: "none",
                      padding: 0,
                      color: "#2563eb",
                      cursor: "pointer",
                      textAlign: "left",
                    }}
                  >
                    {h.query}
                  </button>
                  <span style={{ color: "#6b7280" }}>
                    {" "}
                    — {h.mode} ({h.latency_ms}ms)
                  </span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <h2 style={{ marginTop: "2rem" }}>Graph Debug</h2>
      <div style={{ border: "1px solid #ddd", borderRadius: 8, padding: "1rem" }}>
        <button type="button" onClick={() => setShowGraphDebug((s) => !s)}>
          {showGraphDebug ? "Hide" : "Show"} Graph Debug Panel
        </button>

        {showGraphDebug && (
          <div style={{ marginTop: "1rem", display: "grid", gap: "1.25rem" }}>
            <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: "0.85rem" }}>
              <h3 style={{ margin: "0 0 0.5rem" }}>Entity Linking Tester</h3>
              <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
                <input
                  type="text"
                  value={debugQuery}
                  onChange={(e) => setDebugQuery(e.target.value)}
                  placeholder="Enter query to inspect seed node linking..."
                  style={{ flex: 1, minWidth: 260, padding: "0.45rem 0.6rem" }}
                />
                <button type="button" onClick={() => void testEntityLinking()}>
                  Test Entity Linking
                </button>
              </div>
              {entityDebugError && <p style={{ color: "#ef4444" }}>{entityDebugError}</p>}
              {entityDebug && (
                <div style={{ marginTop: "0.75rem", fontSize: "0.9rem" }}>
                  <div>
                    <strong>Matched aliases:</strong>{" "}
                    {Object.keys(entityDebug.matched_aliases ?? {}).length
                      ? JSON.stringify(entityDebug.matched_aliases)
                      : "none"}
                  </div>
                  <div style={{ marginTop: "0.35rem" }}>
                    <strong>Seed nodes found:</strong>{" "}
                    {(entityDebug.seed_nodes ?? []).length
                      ? entityDebug.seed_nodes.join(", ")
                      : "NONE — Graph RAG will fail"}
                  </div>
                  {(entityDebug.seed_nodes ?? []).length === 0 && (
                    <p style={{ color: "#b91c1c", marginTop: "0.5rem" }}>
                      WARNING: No seed nodes found for this query. Graph RAG will return "I cannot
                      answer." Add an alias for key terms in ENTITY_ALIASES.
                    </p>
                  )}
                </div>
              )}
            </div>

            <div style={{ border: "1px solid #e5e7eb", borderRadius: 8, padding: "0.85rem" }}>
              <h3 style={{ margin: "0 0 0.5rem" }}>Graph Contents</h3>
              <button type="button" onClick={() => void loadGraphSample()}>
                Load Graph Sample
              </button>
              {graphSampleError && <p style={{ color: "#ef4444" }}>{graphSampleError}</p>}
              {graphSample && (
                <div style={{ marginTop: "0.75rem" }}>
                  <p style={{ margin: 0, fontSize: "0.9rem" }}>
                    Total vertices: {graphSample.vertex_count} | Total edges: {graphSample.edge_count}
                  </p>

                  <div style={{ marginTop: "0.65rem", fontSize: "0.85rem" }}>
                    <strong>First 50 vertices</strong>
                    <table style={{ width: "100%", marginTop: "0.35rem", borderCollapse: "collapse" }}>
                      <thead>
                        <tr style={{ textAlign: "left", borderBottom: "1px solid #ddd" }}>
                          <th style={{ padding: "0.25rem" }}>name</th>
                          <th style={{ padding: "0.25rem" }}>entity_type</th>
                          <th style={{ padding: "0.25rem" }}>doc_id</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(graphSample.vertices ?? []).map((v, idx) => (
                          <tr key={`${v.name ?? "v"}-${idx}`} style={{ borderBottom: "1px solid #f0f0f0" }}>
                            <td style={{ padding: "0.25rem" }}>{v.name}</td>
                            <td style={{ padding: "0.25rem" }}>{v.entity_type}</td>
                            <td style={{ padding: "0.25rem" }}>{v.doc_id}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div style={{ marginTop: "0.75rem", fontSize: "0.85rem" }}>
                    <strong>First 30 edges</strong>
                    <div style={{ marginTop: "0.35rem", display: "grid", gap: "0.25rem" }}>
                      {(graphSample.edges_sample ?? []).map((e, idx) => (
                        <div key={`${idx}-${e.src ?? ""}-${e.tgt ?? ""}`}>
                          {e.src} --[{e.rel}]--&gt; {e.tgt} [{e.doc_id}]
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
