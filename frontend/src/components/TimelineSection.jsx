import { useMemo } from "react";
import { Clock3, MousePointerClick } from "lucide-react";

const LANE_Y = { Patent: 28, Paper: 72 };

function parseDate(s) {
  const d = new Date(`${s || ""}T00:00:00Z`);
  return Number.isNaN(d.getTime()) ? null : d;
}

function TimelinePlot({ valid, selected, onSelect }) {
  const times = valid.map((r) => r._date.getTime());
  const min = Math.min(...times);
  const max = Math.max(...times);
  const raw = max - min;
  // Single-doc slices would collapse the axis; open a readable window instead.
  let lo, hi;
  if (raw < 150 * 864e5) {
    const mid = (min + max) / 2;
    lo = mid - 75 * 864e5;
    hi = mid + 75 * 864e5;
  } else {
    const pad = raw * 0.06;
    lo = min - pad;
    hi = max + pad;
  }
  const span = hi - lo;
  const pct = (t) => ((t - lo) / span) * 100;

  const scores = valid.map((r) =>
    r.rerank_score != null ? r.rerank_score : r.rrf_score || 0,
  );
  const slo = Math.min(...scores);
  const shi = Math.max(...scores);
  const size = (s) => (shi > slo ? 22 + 32 * ((s - slo) / (shi - slo)) : 38);

  const tickCount = span <= 400 * 864e5 ? 5 : 7;
  const ticks = [];
  const seenLabels = new Set();
  for (let i = 0; i <= tickCount; i++) {
    const t = new Date(lo + (span * i) / tickCount);
    const label = t.toLocaleDateString("en-US", {
      month: "short",
      ...(span <= 200 * 864e5 ? { day: "numeric" } : {}),
      year: "numeric",
      timeZone: "UTC",
    });
    if (seenLabels.has(label)) continue;
    seenLabels.add(label);
    ticks.push({ left: pct(t.getTime()), label });
  }

  return (
    <div className="timeline-wrap">
      <div
        className="timeline"
        role="img"
        aria-label="Timeline of related patents and papers"
      >
        {["Patent", "Paper"].map((lane) => (
          <div
            key={lane}
            className={`lane-label ${lane === "Paper" ? "paper" : "patent"}`}
            style={{ top: `${LANE_Y[lane]}%` }}
          >
            {lane}s
          </div>
        ))}
        {valid.map((r) => {
          const s = r.rerank_score != null ? r.rerank_score : r.rrf_score || 0;
          const isSel = r.timeline_index === selected;
          return (
            <button
              key={r.doc_id}
              type="button"
              className={`bubble ${r.lane === "Paper" ? "paper" : "patent"} ${
                isSel ? "selected" : ""
              }`}
              style={{
                left: `${pct(r._date.getTime())}%`,
                top: `${LANE_Y[r.lane]}%`,
                width: size(s),
                height: size(s),
                zIndex: isSel ? 55 : 30 - r.lane_rank,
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
            <span key={i} className="tick" style={{ left: `${t.left}%` }}>
              {t.label}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

export default function TimelineSection({ results, selected, onSelect }) {
  const valid = useMemo(
    () =>
      results
        .map((r) => ({ ...r, _date: parseDate(r.date) }))
        .filter((r) => r._date),
    [results],
  );
  const patents = results.filter((r) => r.lane === "Patent").length;
  const papers = results.filter((r) => r.lane === "Paper").length;

  return (
    <section className="glass timeline-card">
      <div className="section-head">
        <div>
          <h2 className="card-title">
            <Clock3 size={17} /> Timeline — relevant patents &amp; papers
          </h2>
          <p className="section-sub">
            {patents} patent{patents === 1 ? "" : "s"} · {papers} paper
            {papers === 1 ? "" : "s"} above the relevance threshold
          </p>
        </div>
        <div className="legend">
          <span>
            <i className="dot patent" /> Patent
          </span>
          <span>
            <i className="dot paper" /> Paper
          </span>
          <span>
            <MousePointerClick size={13} /> Click a bubble for detail
          </span>
        </div>
      </div>

      {valid.length ? (
        <TimelinePlot valid={valid} selected={selected} onSelect={onSelect} />
      ) : (
        <p className="muted small">No dated results to plot.</p>
      )}

      <label className="doc-picker">
        <span>Jump to document</span>
        <select
          value={selected}
          onChange={(e) => onSelect(Number(e.target.value))}
        >
          {results.map((r) => (
            <option key={r.doc_id} value={r.timeline_index}>
              {r.lane} #{r.lane_rank} — {(r.title || r.doc_id).slice(0, 70)}
            </option>
          ))}
        </select>
      </label>
    </section>
  );
}
