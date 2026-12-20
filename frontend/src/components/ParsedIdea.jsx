import { motion } from "framer-motion";
import { BrainCircuit, ChevronDown, Info } from "lucide-react";

export default function ParsedIdea({ parsed, parseFallback }) {
  if (!parsed) return null;
  const queries = parsed.queries || [];
  const features = parsed.features || [];
  if (!parsed.title && !parsed.summary && !features.length && !queries.length) return null;

  return (
    <motion.details
      className="glass parsed"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, ease: "easeOut" }}
    >
      <summary>
        <BrainCircuit size={15} />
        <span>Parsed idea — features &amp; search queries</span>
        {parseFallback && <span className="chip amber">fallback parser</span>}
        <ChevronDown size={15} className="chev" />
      </summary>
      <div className="parsed-body">
        {parsed.title && <p className="parsed-title">{parsed.title}</p>}
        {parsed.summary && <p className="parsed-summary">{parsed.summary}</p>}
        {features.length > 0 && (
          <div className="feature-row">
            <span className="mini-label">Features</span>
            {features.map((f, i) => (
              <span key={i} className="chip">
                {f.text}
              </span>
            ))}
          </div>
        )}
        {queries.length > 0 && (
          <ul className="parsed-queries">
            {queries.map((q, i) => (
              <li key={i}>
                <span className="q-style">{q.style}</span>
                <span>{q.text}</span>
              </li>
            ))}
          </ul>
        )}
        {parseFallback && (
          <p className="parsed-note">
            <Info size={13} /> Parser unavailable — raw-text search was used for this run.
          </p>
        )}
      </div>
    </motion.details>
  );
}
