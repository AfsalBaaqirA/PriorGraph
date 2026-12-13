import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
const TOP_PER_LANE = 15;

async function apiPost(path, body, signal) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
  return data;
}

function parseDate(s) {
  const d = new Date(`${s || ""}T00:00:00Z`);
  return Number.isNaN(d.getTime()) ? null : d;
}

function TimelineChart({ results, selected, onSelect }) {
  const valid = useMemo(
    () =>
      results
        .map((r) => ({ ...r, _date: parseDate(r.date) }))
        .filter((r) => r._date),
    [results]
  );
  if (!valid.length) return <p className="muted">No dated results to plot.</p>;

  const times = valid.map((r) => r._date.getTime());
  const min = Math.min(...times), max = Math.max(...times);
  const pad = (max - min || 864e5) * 0.06;
  const lo = min - pad, hi = max + pad;
  const pct = (t) => ((t.getTime() - lo) / (hi - lo)) * 100;

  const scores = valid.map((r) => (r.rerank_score != null ? r.rerank_score : r.rrf_score || 0));
  const slo = Math.min(...scores), shi = Math.max(...scores);
  const size = (s) => (shi > slo ? 20 + 34 * ((s - slo) / (shi - slo)) : 36);

  const ticks = [];
  for (let i = 0; i <= 7; i++) {
    const t = new Date(lo + ((hi - lo) * i) / 7);
    ticks.push({ left: pct(t), label: t.toLocaleDateString("en-US", { month: "short", year: "numeric", timeZone: "UTC" }) });
  }

  const laneY = { Patent: 30, Paper: 70 };
  return (
    <div className="timeline" role="img" aria-label="Timeline of related patents and papers">
      {["Patent", "Paper"].map((lane) => (
        <div key={lane} className="lane-label" style={{ top: `${laneY[lane]}%` }}>{lane}s</div>
      ))}
      {valid.map((r) => {
        const s = r.rerank_score != null ? r.rerank_score : r.rrf_score || 0;
        const isSel = r.timeline_index === selected;
        return (
          <button
            key={r.doc_id}
            type="button"
            className={`bubble ${r.lane === "Paper" ? "paper" : "patent"} ${isSel ? "selected" : ""}`}
            style={{
              left: `${pct(r._date)}%`, top: `${laneY[r.lane]}%`,
              width: size(s), height: size(s), zIndex: isSel ? 50 : 30 - r.lane_rank,
            }}
            title={`${r.lane} #${r.lane_rank}: ${r.title} (${r.date})`}
            onClick={() => onSelect(r.timeline_index)}
            aria-label={`${r.lane} rank ${r.lane_rank}: ${r.title}`}
          >
            {r.lane_rank}
          </button>
        );
      })}
      <div className="axis">
        {ticks.map((t, i) => (
          <span key={i} className="tick" style={{ left: `${t.left}%` }}>{t.label}</span>
        ))}
      </div>
    </div>
  );
}

export default function App() {
  const [idea, setIdea] = useState("");
  const [submittedIdea, setSubmittedIdea] = useState("");
  const [useExpansion, setUseExpansion] = useState(true);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [results, setResults] = useState([]);
  const [parsed, setParsed] = useState(null);
  const [parseFallback, setParseFallback] = useState(false);
  const [runToken, setRunToken] = useState(null);
  const [selected, setSelected] = useState(0);
  const [summary, setSummary] = useState(null);
  const [relevance, setRelevance] = useState(null);
  const [report, setReport] = useState(null);
  const [reportBusy, setReportBusy] = useState(false);
  const [backendReady, setBackendReady] = useState(null);
  const [hasSearched, setHasSearched] = useState(false);
  const abortRef = useRef(null);

  const doc = results[selected] || null;

  // Backend readiness (first-run builds happen server-side in a thread)
  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/status`);
        const data = await res.json();
        if (!alive) return;
        setBackendReady(data.ready ? "ready" : data.building ? "building" : data.error ? "error" : "waiting");
        if (!data.ready && !data.error) setTimeout(poll, 3000);
      } catch {
        if (alive) { setBackendReady("waiting"); setTimeout(poll, 3000); }
      }
    };
    poll();
    return () => { alive = false; };
  }, []);

  // Restore a shared run from ?run=<token>
  useEffect(() => {
    const token = new URLSearchParams(window.location.search).get("run");
    if (!token) return;
    fetch(`${API_BASE}/api/runs/${token}`)
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (!data) return;
        setResults(data.results);
        setRunToken(token);
        setHasSearched(true);
      })
      .catch(() => {});
  }, []);

  // On selection: fetch summary + relevance (server-side caches make repeats free)
  useEffect(() => {
    if (!doc) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setSummary({ status: "loading" });
    setRelevance({ status: "loading" });

    apiPost("/api/summary", { doc }, controller.signal)
      .then((d) => setSummary({ status: "ok", ...d }))
      .catch((e) => { if (e.name !== "AbortError") setSummary({ status: "error", message: e.message }); });

    apiPost("/api/relevance", { doc, idea: submittedIdea || undefined, run_token: runToken || undefined }, controller.signal)
      .then((d) => setRelevance({ status: "ok", ...d }))
      .catch((e) => { if (e.name !== "AbortError") setRelevance({ status: "error", message: e.message }); });

    return () => controller.abort();
  }, [doc, submittedIdea, runToken]);

  const handleExplore = useCallback(async (e) => {
    e.preventDefault();
    if (idea.trim().length < 20) { setError("Please enter a slightly longer description (≥ 20 characters)."); return; }
    setError(""); setBusy("Searching patents & papers…"); setReport(null);
    try {
      const data = await apiPost("/api/explore", { idea: idea.trim(), use_expansion: useExpansion });
      setResults(data.results);
      setHasSearched(true);
      setParsed(data.parsed);
      setParseFallback(data.parse_fallback);
      setRunToken(data.run_token);
      setSubmittedIdea(idea.trim());
      setSelected(0);
      window.history.replaceState(null, "", `?run=${data.run_token}`);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy("");
    }
  }, [idea, useExpansion]);

  const handleReport = async () => {
    const text = (submittedIdea || idea).trim();
    if (text.length < 20) { setError("Enter an idea above, then generate the report."); return; }
    setReportBusy(true); setError("");
    try {
      const data = await apiPost("/api/report", { idea: text, use_expansion: useExpansion });
      setReport(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setReportBusy(false);
    }
  };

  return (
    <div className="page">
      <header className="hero">
        <h1>PriorGraph</h1>
        <p className="tagline">Prior-art explorer — related patents &amp; papers, feature by feature, with verified quotes.</p>
        <p className="warn">
          Exploration only, not legal advice. Don’t paste a real unpublished invention:
          free LLM tiers may log or train on inputs. Your idea is hashed, never stored raw.
        </p>
      </header>

      {backendReady === "building" && (
        <div className="banner">First-run setup: building corpus &amp; indexes on the server (one-off, a few minutes)…</div>
      )}
      {backendReady === "error" && <div className="banner error">Server data setup failed — see backend terminal logs.</div>}
      {error && <div className="banner error">{error}</div>}

      <form className="explore card" onSubmit={handleExplore}>
        <label htmlFor="idea">Describe your invention idea</label>
        <textarea
          id="idea" rows={4} value={idea}
          onChange={(e) => setIdea(e.target.value)}
          placeholder="e.g. A wearable patch that measures sweat conductivity and warns when hydration drops…"
        />
        <div className="row">
          <label className="check">
            <input type="checkbox" checked={useExpansion} onChange={(e) => setUseExpansion(e.target.checked)} />
            Use AI query expansion (parser)
          </label>
          <button className="primary" type="submit" disabled={!!busy || backendReady === "building"}>
            {busy || "Explore"}
          </button>
        </div>
        {runToken && <p className="muted small">Share this run: <code>?run={runToken}</code> (no login; stored 30 days)</p>}
      </form>

      {parsed && results.length > 0 && (
        <details className="card parsed">
          <summary>Parsed idea — features &amp; search queries{parseFallback ? " (parser unavailable, raw-text search used)" : ""}</summary>
          {parsed.title && <p><strong>{parsed.title}</strong></p>}
          {parsed.summary && <p>{parsed.summary}</p>}
          {parsed.features?.length > 0 && (
            <p><strong>Features:</strong> {parsed.features.map((f) => f.text).join(" · ")}</p>
          )}
          <ul>
            {(parsed.queries || []).map((q, i) => (
              <li key={i}><code>{q.style}</code> {q.text}</li>
            ))}
          </ul>
        </details>
      )}

      {hasSearched && results.length === 0 && (
        <section className="card">
          <h2>Timeline</h2>
          <p>No sufficiently relevant patents or papers found for this idea in this corpus
          (results below the relevance threshold are hidden rather than padded to 15).
          It may be outside the current slice (2017 medical-imaging patents + live arXiv) —
          try related medical terms, or check a different area.</p>
        </section>
      )}

      {results.length > 0 && (
        <>
          <section className="card">
            <h2>Timeline — relevant patents &amp; papers</h2>
            <p className="muted small">
              {results.filter((r) => r.lane === "Patent").length} patents ·{" "}
              {results.filter((r) => r.lane === "Paper").length} papers passing the relevance threshold
              (up to {TOP_PER_LANE} per lane; below-threshold hits are hidden)
            </p>
            <TimelineChart results={results} selected={selected} onSelect={setSelected} />
            <div className="legend">
              <span><i className="dot patent" /> Patent</span>
              <span><i className="dot paper" /> Paper</span>
              <span className="muted">bubble size/number = relevance rank · click a bubble for detail ↓</span>
            </div>
            <label className="select-label">
              Or choose a document:
              <select value={selected} onChange={(e) => setSelected(Number(e.target.value))}>
                {results.map((r) => (
                  <option key={r.doc_id} value={r.timeline_index}>
                    {r.lane} #{r.lane_rank} — {r.title.slice(0, 70)}
                  </option>
                ))}
              </select>
            </label>
          </section>

          {doc && (
            <section className="card detail">
              <div className="detail-head">
                <h2>{doc.title || doc.doc_id}</h2>
                {doc.url && (
                  <a className="open-btn" href={doc.url} target="_blank" rel="noreferrer">
                    {doc.source === "arxiv" ? "Open on arXiv ↗" : "Open original ↗"}
                  </a>
                )}
              </div>
              <div className="chips">
                <span>{doc.lane} #{doc.lane_rank}</span>
                <span>{doc.date || "—"}</span>
                <span>rerank {doc.rerank_score != null ? Number(doc.rerank_score).toFixed(3) : "—"}</span>
                <span>{doc.source}</span>
                {doc.labels && <span>{doc.labels}</span>}
              </div>
              {doc.abstract && <p className="abstract">{doc.abstract}</p>}

              <div className="grid2">
                <div className="panel">
                  <h3>AI summary</h3>
                  {summary?.status === "loading" && <p className="muted">Generating / loading cached summary…</p>}
                  {summary?.status === "ok" && (
                    <>
                      <ReactMarkdown>{summary.summary}</ReactMarkdown>
                      <p className="muted small">{summary.cached ? "cached" : "generated"} · {summary.model}</p>
                    </>
                  )}
                  {summary?.status === "error" && <p className="muted">Summary unavailable right now ({summary.message}). Abstract above is the source text.</p>}
                </div>
                <div className="panel">
                  <h3>Why this matters to your idea</h3>
                  {relevance?.status === "loading" && <p className="muted">Checking relevance…</p>}
                  {relevance?.status === "ok" && relevance.markdown && (
                    <>
                      <ReactMarkdown>{relevance.markdown}</ReactMarkdown>
                      {relevance.quotes?.map((q, i) => <blockquote key={i}>“{q}”</blockquote>)}
                      <p className="muted small">quotes verified verbatim · {relevance.cached ? "cached" : "generated"}</p>
                    </>
                  )}
                  {relevance?.status === "ok" && !relevance.markdown && (
                    <p className="muted">{relevance.unavailable || "No quote-verifiable relevance note for this document."}</p>
                  )}
                  {relevance?.status === "error" && <p className="muted">Relevance unavailable right now ({relevance.message}).</p>}
                </div>
              </div>
            </section>
          )}
        </>
      )}

      <section className="card report">
        <h2>Full prior-art report</h2>
        <p className="muted">Feature-by-feature judging of the top results with verbatim quote verification, then a 3-section report.</p>
        <button className="primary" onClick={handleReport} disabled={reportBusy}>
          {reportBusy ? "Generating report (judging + verifying)…" : "Generate full report"}
        </button>
        {report && (
          <div className="report-body">
            {report.parse_fallback && <p className="banner">Parser unavailable during this run — raw-text search was used.</p>}
            <h3>1. Possibly already patented or published</h3>
            {report.report.possibly_patented_or_published.length ? (
              <div className="tablewrap">
                <table>
                  <thead><tr><th>Feature</th><th>Label</th><th>Document</th><th>Verified quote</th><th>Link</th></tr></thead>
                  <tbody>
                    {report.report.possibly_patented_or_published.map((r, i) => (
                      <tr key={i}>
                        <td>{r.feature}</td><td>{r.label}</td>
                        <td>{r.title}<br /><span className="muted small">{r.doc_id}</span></td>
                        <td>“{r.quote}”</td>
                        <td>{r.url ? <a href={r.url} target="_blank" rel="noreferrer">open ↗</a> : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <p>No verified overlaps in the judged results.</p>}
            <h3>2. Related work that could speed you up</h3>
            <ReactMarkdown>{report.report.related_work_markdown}</ReactMarkdown>
            <h3>3. Open space</h3>
            <ReactMarkdown>{report.report.open_space_markdown}</ReactMarkdown>
            <p className="muted small">{report.report.disclaimer}</p>
            <details>
              <summary>Run metrics</summary>
              <pre>{JSON.stringify(report.metrics, null, 2)}</pre>
              <p className="muted small">run_token={report.run_token}</p>
            </details>
          </div>
        )}
      </section>

      <footer className="muted small">
        Sources: HUPD patent applications (2017, medical-imaging slice) and live arXiv metadata.
        Exploration only, not legal advice.
      </footer>
    </div>
  );
}
