import { motion } from "framer-motion";
import ReactMarkdown from "react-markdown";
import {
  ArrowUpRight,
  CalendarDays,
  Database,
  Gauge,
  Quote,
  Sparkles,
  Tag,
  Target,
} from "lucide-react";

const SKELETON_WIDTHS = [94, 86, 72, 58, 66, 48];

function Skeleton({ lines = 4 }) {
  return (
    <div className="skeleton" aria-hidden="true">
      {Array.from({ length: lines }, (_, i) => (
        <span key={i} style={{ width: `${SKELETON_WIDTHS[i % SKELETON_WIDTHS.length]}%` }} />
      ))}
    </div>
  );
}

export default function DocDetail({ doc, summary, relevance }) {
  const isPaper = doc.lane === "Paper";

  return (
    <motion.section
      key={doc.doc_id}
      className="glass detail"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className="detail-head">
        <div className="detail-title-wrap">
          <span className={`lane-tag ${isPaper ? "paper" : "patent"}`}>
            {doc.lane} #{doc.lane_rank}
          </span>
          <h2>{doc.title || doc.doc_id}</h2>
        </div>
        {doc.url && (
          <a className="btn-ghost" href={doc.url} target="_blank" rel="noreferrer">
            {doc.source === "arxiv" ? "Open on arXiv" : "Open original"}
            <ArrowUpRight size={14} />
          </a>
        )}
      </div>

      <div className="meta-row">
        <span className="meta-item">
          <CalendarDays size={13} /> {doc.date || "—"}
        </span>
        <span className="meta-item">
          <Gauge size={13} /> Relevance score{" "}
          {doc.rerank_score != null ? Number(doc.rerank_score).toFixed(3) : "—"}
        </span>
        <span className="meta-item">
          <Database size={13} /> {doc.source}
        </span>
        {doc.labels && (
          <span className="meta-item">
            <Tag size={13} /> {doc.labels}
          </span>
        )}
      </div>

      {doc.abstract && <p className="abstract">{doc.abstract}</p>}

      <div className="grid2">
        <div className="panel">
          <div className="panel-head">
            <Sparkles size={15} />
            <h3>AI summary</h3>
          </div>
          {summary?.status === "loading" && <Skeleton lines={4} />}
          {summary?.status === "ok" && (
            <div className="prose">
              <ReactMarkdown>{summary.summary}</ReactMarkdown>
            </div>
          )}
          {summary?.status === "error" && (
            <p className="panel-note">
              Summary unavailable right now ({summary.message}). The abstract above is the
              source text.
            </p>
          )}
        </div>

        <div className="panel">
          <div className="panel-head violet">
            <Target size={15} />
            <h3>Why this matters to your idea</h3>
          </div>
          {relevance?.status === "loading" && <Skeleton lines={4} />}
          {relevance?.status === "ok" && relevance.markdown && (
            <>
              <div className="prose">
                <ReactMarkdown>{relevance.markdown}</ReactMarkdown>
              </div>
              {relevance.quotes?.length > 0 && (
                <div className="quotes">
                  {relevance.quotes.map((q, i) => (
                    <blockquote key={i} className="quote">
                      <Quote size={12} />
                      {q}
                    </blockquote>
                  ))}
                </div>
              )}
            </>
          )}
          {relevance?.status === "ok" && !relevance.markdown && (
            <p className="panel-note">
              {relevance.unavailable ||
                "No quote-verifiable relevance note for this document."}
            </p>
          )}
          {relevance?.status === "error" && (
            <p className="panel-note">
              Relevance unavailable right now ({relevance.message}).
            </p>
          )}
        </div>
      </div>
    </motion.section>
  );
}
