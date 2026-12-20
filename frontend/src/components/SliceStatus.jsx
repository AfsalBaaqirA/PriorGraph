import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Loader2,
  RefreshCw,
  Sparkles,
  Wand2,
} from "lucide-react";
import { apiGet } from "../api";

const SOURCE_LABELS = { hupd: "HUPD patents", arxiv: "arXiv papers" };

export default function SliceStatus({ slice, onRerun, busy }) {
  const [poll, setPoll] = useState(null);
  const [completedHere, setCompletedHere] = useState(false);
  const sliceId = slice?.slice_id;
  const initialStatus = slice?.status;

  // While the backend builds a slice in its thread, poll until it is done.
  useEffect(() => {
    if (!sliceId || initialStatus === "ready") return;
    let alive = true;
    let tries = 0;
    let timer = null;
    const tick = async () => {
      if (!alive || tries >= 200) return;
      tries += 1;
      try {
        const d = await apiGet(`/api/slices/${sliceId}/status`);
        if (!alive) return;
        if (d.status === "complete") {
          setPoll(d);
          setCompletedHere(true);
          return;
        }
        if (d.status === "failed") {
          setPoll(d);
          return;
        }
        setPoll(d);
      } catch {
        /* transient poll failure: retry */
      }
      timer = setTimeout(tick, 3000);
    };
    timer = setTimeout(tick, 1800);
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [sliceId, initialStatus]);

  if (!slice) return null;

  const spec = slice.spec || {};
  const status =
    slice.status === "ready"
      ? "ready"
      : completedHere
        ? "complete"
        : poll?.status === "failed"
          ? "failed"
          : slice.status;
  const building = status === "building" || status === "unknown";
  const ready = status === "ready";
  const complete = status === "complete";
  const failed = status === "failed";
  const counts = (complete ? poll?.counts : slice.counts) || null;
  const name = spec.slice_name || spec.keywords?.[0] || "Custom slice";
  const years =
    spec.year_min != null && spec.year_max != null
      ? `${spec.year_min}–${spec.year_max}`
      : null;
  const warnings = (poll?.warnings && poll.warnings.length ? poll.warnings : slice.warnings) || [];

  return (
    <section
      className={`glass slice-bar ${building ? "building" : failed ? "failed" : ""}`}
      aria-live="polite"
    >
      <div className="slice-top">
        <div className="slice-icon">
          {building ? (
            <Loader2 size={15} className="spin" />
          ) : failed ? (
            <AlertTriangle size={15} />
          ) : (
            <CheckCircle2 size={15} />
          )}
        </div>
        <div className="slice-title">
          <strong>
            {complete
              ? "Slice built — rerun to search this corpus"
              : ready
                ? "Matched an existing local slice"
                : failed
                  ? "Slice build failed"
                  : "Building a focused slice in the background"}
          </strong>
          <span>
            {name}
            {building ? " · showing provisional results below while it indexes" : ""}
            {ready ? " · results below come from this slice" : ""}
          </span>
        </div>
        {complete && onRerun && (
          <button type="button" className="btn-ghost" onClick={onRerun} disabled={busy}>
            {busy ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
            Search with this slice
          </button>
        )}
      </div>

      <div className="chips">
        {slice.slice_fallback ? (
          <span className="chip amber">
            <Wand2 size={12} /> Deterministic fallback spec
          </span>
        ) : (
          <span className="chip teal">
            <Sparkles size={12} /> AI-designed spec
          </span>
        )}
        {(spec.sources || []).map((s) => (
          <span key={s} className="chip">
            {SOURCE_LABELS[s] || s}
          </span>
        ))}
        {(spec.cpc_prefixes || []).map((p) => (
          <span key={p} className="chip">
            CPC {p}
          </span>
        ))}
        {(spec.arxiv_categories || []).map((c) => (
          <span key={c} className="chip violet">
            {c}
          </span>
        ))}
        {years && <span className="chip">{years}</span>}
        {(spec.keywords || []).slice(0, 3).map((k) => (
          <span key={k} className="chip">
            “{k}”
          </span>
        ))}
        {complete && counts && (
          <span className="chip teal">
            {counts.paper ?? 0} papers · {counts.patent ?? 0} patents indexed
          </span>
        )}
        {building && slice.patent_candidate_count != null && (
          <span className="chip">
            ~{slice.patent_candidate_count} patent candidates
          </span>
        )}
      </div>

      {warnings.map((w, i) => (
        <p key={i} className="slice-warn">
          <AlertTriangle size={12} /> {w}
        </p>
      ))}
    </section>
  );
}
