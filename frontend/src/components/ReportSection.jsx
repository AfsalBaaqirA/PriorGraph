import ReactMarkdown from "react-markdown";
import {
  AlertTriangle,
  ChevronDown,
  ExternalLink,
  FileText,
  Loader2,
  Sparkles,
} from "lucide-react";

export default function ReportSection({ report, reportBusy, onGenerate }) {
  return (
    <section className="glass report">
      <div className="report-top">
        <div>
          <h2 className="card-title">
            <FileText size={17} /> Full prior-art report
          </h2>
          <p>
            Feature-by-feature judging of the top results with verbatim quote verification,
            then a three-section report.
          </p>
        </div>
        <button className="btn-primary" onClick={onGenerate} disabled={reportBusy}>
          {reportBusy ? <Loader2 size={15} className="spin" /> : <Sparkles size={15} />}
          {reportBusy ? "Judging & verifying…" : "Generate full report"}
        </button>
      </div>

      {report && (
        <div className="report-body">
          {report.parse_fallback && (
            <p className="banner">
              <AlertTriangle size={15} /> Parser unavailable during this run — raw-text
              search was used.
            </p>
          )}

          <h3>
            <span className="num">1</span> Possibly already patented or published
          </h3>
          {report.report.possibly_patented_or_published.length ? (
            <div className="tablewrap">
              <table>
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Label</th>
                    <th>Document</th>
                    <th>Verified quote</th>
                    <th>Link</th>
                  </tr>
                </thead>
                <tbody>
                  {report.report.possibly_patented_or_published.map((r, i) => (
                    <tr key={i}>
                      <td>{r.feature}</td>
                      <td>
                        <span className="label-pill">{r.label}</span>
                      </td>
                      <td>
                        <div className="doc-title">{r.title}</div>
                        <span className="doc-id">{r.doc_id}</span>
                      </td>
                      <td>
                        <span className="quote-cell">“{r.quote}”</span>
                      </td>
                      <td>
                        {r.url ? (
                          <a className="doc-link" href={r.url} target="_blank" rel="noreferrer">
                            open <ExternalLink size={12} />
                          </a>
                        ) : (
                          "—"
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="panel-note">No verified overlaps in the judged results.</p>
          )}

          <h3>
            <span className="num">2</span> Related work that could speed you up
          </h3>
          <div className="prose">
            <ReactMarkdown>{report.report.related_work_markdown}</ReactMarkdown>
          </div>

          <h3>
            <span className="num">3</span> Open space
          </h3>
          <div className="prose">
            <ReactMarkdown>{report.report.open_space_markdown}</ReactMarkdown>
          </div>

          <p className="disclaimer">{report.report.disclaimer}</p>

          <details className="metrics">
            <summary>
              <ChevronDown size={14} /> Run metrics
            </summary>
            <pre>{JSON.stringify(report.metrics, null, 2)}</pre>
            <p className="metric-foot">run_token={report.run_token}</p>
          </details>
        </div>
      )}
    </section>
  );
}
