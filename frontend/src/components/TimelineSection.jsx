import { useMemo, useState } from "react";
import {
  Clock3,
  MousePointerClick,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";

const DAY = 864e5;
const LANE_Y = { Patent: 26, Paper: 74 };
const MIN_WINDOW = 150 * DAY;
const MAX_ZOOM = 10;

function parseDate(s) {
  const d = new Date(`${s || ""}T00:00:00Z`);
  return Number.isNaN(d.getTime()) ? null : d;
}

function buildTicks(lo, span) {
  const tickCount = span <= 70 * DAY ? 4 : span <= 420 * DAY ? 5 : 6;
  const format =
    span <= 70 * DAY
      ? { month: "short", day: "numeric" }
      : { month: "short", year: "numeric" };

  const ticks = [];
  const seen = new Set();
  // Keep labels off the very edges so they are never clipped.
  for (let i = 1; i < tickCount; i++) {
    const t = new Date(lo + (span * i) / tickCount);
    const label = t.toLocaleDateString("en-US", {
      ...format,
      timeZone: "UTC",
    });
    if (seen.has(label)) continue;
    seen.add(label);
    ticks.push({ left: (i / tickCount) * 100, label });
  }
  return ticks;
}

function TimelinePlot({ valid, selected, onSelect, zoom, pan }) {
  const times = valid.map((r) => r._date.getTime());
  const min = Math.min(...times);
  const max = Math.max(...times);
  const raw = max - min;

  // Default view (zoom = 1) is computed from the final result set so every
  // bubble fits with breathing room, even for a single-document slice.
  const pad = Math.max(raw * 0.18, MIN_WINDOW * 0.18);
  const fullSpan = Math.max(raw + 2 * pad, MIN_WINDOW);
  const mid = (min + max) / 2;
  const fullLo = mid - fullSpan / 2;

  const visibleSpan = fullSpan / zoom;
  const lo = fullLo + pan * (fullSpan - visibleSpan);
  const pct = (t) => ((t - lo) / visibleSpan) * 100;

  const scores = valid.map((r) =>
    r.rerank_score != null ? r.rerank_score : r.rrf_score || 0,
  );
  const slo = Math.min(...scores);
  const shi = Math.max(...scores);
  const size = (s) => (shi > slo ? 22 + 28 * ((s - slo) / (shi - slo)) : 36);

  const ticks = buildTicks(lo, visibleSpan);

  return (
    <div className="timeline">
      <span className="lane-heading patent">
        <i className="dot patent" /> Patents
      </span>
      <span className="lane-heading paper">
        <i className="dot paper" /> Papers
      </span>

      <div className="timeline-viewport">
        {ticks.map((t, i) => (
          <span
            key={`grid-${i}`}
            className="gridline"
            style={{ left: `${t.left}%` }}
            aria-hidden="true"
          />
        ))}
        <span className="axis-line" aria-hidden="true" />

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

        {ticks.map((t, i) => (
          <span key={`tick-${i}`} className="tick" style={{ left: `${t.left}%` }}>
            {t.label}
          </span>
        ))}
      </div>
    </div>
  );
}

export default function TimelineSection({ results, selected, onSelect }) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState(0.5);

  const valid = useMemo(
    () =>
      results
        .map((r) => ({ ...r, _date: parseDate(r.date) }))
        .filter((r) => r._date),
    [results],
  );
  const patents = results.filter((r) => r.lane === "Patent").length;
  const papers = results.filter((r) => r.lane === "Paper").length;
  const zoomed = zoom > 1.01;
  const zoomFill = ((zoom - 1) / (MAX_ZOOM - 1)) * 100;

  const resetView = () => {
    setZoom(1);
    setPan(0.5);
  };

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
        <>
          <div className="timeline-controls">
            <div className="zoom-control">
              <ZoomOut size={14} aria-hidden="true" />
              <span className="control-label">Zoom</span>
              <input
                type="range"
                min="1"
                max={MAX_ZOOM}
                step="0.1"
                value={zoom}
                onChange={(e) => {
                  const z = Number(e.target.value);
                  setZoom(z);
                  if (z <= 1.01) setPan(0.5);
                }}
                style={{ "--fill": `${zoomFill}%` }}
                aria-label="Timeline zoom"
              />
              <ZoomIn size={14} aria-hidden="true" />
              <output className="zoom-value">
                {zoom === 1 ? "1×" : `${zoom.toFixed(1)}×`}
              </output>
            </div>

            {zoomed && (
              <div className="pan-control">
                <span className="control-label">Window</span>
                <input
                  type="range"
                  min="0"
                  max="1"
                  step="0.005"
                  value={pan}
                  onChange={(e) => setPan(Number(e.target.value))}
                  style={{ "--fill": `${pan * 100}%` }}
                  aria-label="Timeline window position"
                />
                <button
                  type="button"
                  className="zoom-reset"
                  onClick={resetView}
                  title="Fit all bubbles"
                >
                  <RotateCcw size={12} /> Fit all
                </button>
              </div>
            )}
          </div>

          <div className="timeline-wrap">
            <TimelinePlot
              valid={valid}
              selected={selected}
              onSelect={onSelect}
              zoom={zoom}
              pan={pan}
            />
          </div>
        </>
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
