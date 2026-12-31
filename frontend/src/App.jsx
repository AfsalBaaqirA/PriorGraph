import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, MotionConfig, motion } from "framer-motion";
import {
  AlertTriangle,
  Database,
  SearchX,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { Analytics } from "@vercel/analytics/react";
import "./App.css";
import { API_BASE, apiPost } from "./api";
import Header from "./components/Header";
import ExploreForm from "./components/ExploreForm";
import LoadingState from "./components/LoadingState";
import SliceStatus from "./components/SliceStatus";
import ParsedIdea from "./components/ParsedIdea";
import TimelineSection from "./components/TimelineSection";
import DocDetail from "./components/DocDetail";
import ReportSection from "./components/ReportSection";

export default function App() {
  const [idea, setIdea] = useState("");
  const [submittedIdea, setSubmittedIdea] = useState("");
  const [useExpansion, setUseExpansion] = useState(true);
  const [busy, setBusy] = useState("");
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState("");
  const [results, setResults] = useState([]);
  const [parsed, setParsed] = useState(null);
  const [parseFallback, setParseFallback] = useState(false);
  const [runToken, setRunToken] = useState(null);
  const [slice, setSlice] = useState(null);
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
        setBackendReady(
          data.ready ? "ready" : data.building ? "building" : data.error ? "error" : "waiting",
        );
        if (!data.ready && !data.error) setTimeout(poll, 3000);
      } catch {
        if (alive) {
          setBackendReady("waiting");
          setTimeout(poll, 3000);
        }
      }
    };
    poll();
    return () => {
      alive = false;
    };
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
    const docId = doc.doc_id;

    apiPost("/api/summary", { doc }, controller.signal)
      .then((d) => setSummary({ status: "ok", docId, ...d }))
      .catch((e) => {
        if (e.name !== "AbortError")
          setSummary({ status: "error", docId, message: e.message });
      });

    apiPost(
      "/api/relevance",
      { doc, idea: submittedIdea || undefined, run_token: runToken || undefined },
      controller.signal,
    )
      .then((d) => setRelevance({ status: "ok", docId, ...d }))
      .catch((e) => {
        if (e.name !== "AbortError")
          setRelevance({ status: "error", docId, message: e.message });
      });

    return () => controller.abort();
  }, [doc, submittedIdea, runToken]);

  // Show loading for the newly selected doc while its panels resolve.
  const summaryForDoc =
    summary && doc && summary.docId === doc.doc_id
      ? summary
      : doc
        ? { status: "loading" }
        : null;
  const relevanceForDoc =
    relevance && doc && relevance.docId === doc.doc_id
      ? relevance
      : doc
        ? { status: "loading" }
        : null;

  const runExplore = useCallback(
    async (rawText) => {
      const text = rawText.trim();
      if (text.length < 20) {
        setError("Please enter a slightly longer description (≥ 20 characters).");
        return;
      }
      setError("");
      setReport(null);
      setSearching(true);
      setHasSearched(true);
      setParsed(null);
      setParseFallback(false);
      setSlice(null);
      setResults([]);
      setSelected(0);
      setBusy("Searching patents & papers…");
      try {
        const data = await apiPost("/api/explore", {
          idea: text,
          use_expansion: useExpansion,
        });
        setResults(data.results || []);
        setParsed(data.parsed || null);
        setParseFallback(!!data.parse_fallback);
        setRunToken(data.run_token);
        setSubmittedIdea(text);
        setSlice(data.slice || null);
        window.history.replaceState(null, "", `?run=${data.run_token}`);
      } catch (err) {
        setError(err.message);
      } finally {
        setBusy("");
        setSearching(false);
      }
    },
    [useExpansion],
  );

  const handleExplore = useCallback(
    (e) => {
      e.preventDefault();
      runExplore(idea);
    },
    [idea, runExplore],
  );

  const handleRerun = useCallback(() => {
    runExplore(submittedIdea || idea);
  }, [submittedIdea, idea, runExplore]);

  const handleReport = async () => {
    const text = (submittedIdea || idea).trim();
    if (text.length < 20) {
      setError("Enter an idea above, then generate the report.");
      return;
    }
    setReportBusy(true);
    setError("");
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
    <MotionConfig reducedMotion="user">
      <div className="app">
        <div className="bg" aria-hidden="true" />

        <Header backendReady={backendReady} />

        <main className={`page ${hasSearched ? "is-active" : "is-landing"}`}>
          {!hasSearched && (
            <motion.section
              className="hero"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35, ease: "easeOut" }}
            >
              <span className="eyebrow">
                <Sparkles size={12} /> Idea-driven prior-art search
              </span>
              <h1>
                Find the prior art <span className="grad">behind your idea.</span>
              </h1>
              <p className="tagline">
                Describe your invention. PriorGraph builds a focused slice of patents and
                papers around it, then ranks what matters with quote-verified relevance.
              </p>
            </motion.section>
          )}

          {backendReady === "building" && (
            <div className="banner">
              <Database size={14} /> First-run setup: building corpus &amp; indexes on the
              server (one-off, a few minutes)…
            </div>
          )}
          {backendReady === "error" && (
            <div className="banner error">
              <AlertTriangle size={14} /> Server data setup failed — see backend terminal logs.
            </div>
          )}
          {error && (
            <div className="banner error" role="alert">
              <AlertTriangle size={14} /> {error}
            </div>
          )}

          <motion.div
            layout="position"
            transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
            className={`composer-wrap ${hasSearched ? "active" : "landing"}`}
          >
            <ExploreForm
              idea={idea}
              setIdea={setIdea}
              useExpansion={useExpansion}
              setUseExpansion={setUseExpansion}
              busy={busy}
              disabled={backendReady === "building"}
              onSubmit={handleExplore}
              runToken={runToken}
            />
            {!hasSearched && (
              <p className="landing-note">
                <ShieldAlert size={13} />
                <span>
                  Exploration only, not legal advice. Don’t paste a real unpublished invention —
                  free LLM tiers may log or train on inputs. Your idea is hashed, never stored
                  raw.
                </span>
              </p>
            )}
          </motion.div>

          {searching && <LoadingState />}

          {!searching && hasSearched && slice && (
            <SliceStatus
              key={slice.slice_id}
              slice={slice}
              onRerun={handleRerun}
              busy={!!busy}
            />
          )}

          {!searching && hasSearched && <ParsedIdea parsed={parsed} parseFallback={parseFallback} />}

          {!searching && hasSearched && !error && results.length === 0 && (
            <section className="glass empty">
              <div className="empty-icon">
                <SearchX size={18} />
              </div>
              <h2>No sufficiently relevant matches yet</h2>
              <p>
                Results below the relevance threshold are hidden rather than padded. Your idea
                may fall outside the current corpus — try more specific domain terms, or watch
                the slice status above while it builds in the background.
              </p>
            </section>
          )}

          {!searching && hasSearched && results.length > 0 && (
            <div className="results">
              <TimelineSection
                key={runToken || "results"}
                results={results}
                selected={selected}
                onSelect={setSelected}
              />
              <AnimatePresence mode="wait">
                {doc && (
                  <DocDetail
                    key={doc.doc_id}
                    doc={doc}
                    summary={summaryForDoc}
                    relevance={relevanceForDoc}
                  />
                )}
              </AnimatePresence>
            </div>
          )}

          {!searching && hasSearched && (
            <ReportSection
              report={report}
              reportBusy={reportBusy}
              onGenerate={handleReport}
            />
          )}

          {hasSearched && (
            <footer>
              <div className="foot-row">
                <Database size={11} /> Patents from HUPD · Papers from arXiv · Corpora local to
                each idea-driven slice
              </div>
              <div>Exploration only — not legal advice.</div>
            </footer>
          )}
        </main>
      </div>
      <Analytics />
    </MotionConfig>
  );
}
