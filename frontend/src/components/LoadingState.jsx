import { motion } from "framer-motion";
import { Loader2 } from "lucide-react";

export default function LoadingState() {
  return (
    <motion.div
      className="loading-state"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: "easeOut" }}
      aria-live="polite"
    >
      <div className="loading-head">
        <Loader2 size={13} className="spin" />
        <span>Searching patents &amp; papers…</span>
      </div>

      <div className="glass loading-card">
        <div className="loading-row">
          <span className="skeleton-line w-40" />
        </div>
        <div className="loading-plot">
          <span className="loading-dot" style={{ left: "18%", top: "28%" }} />
          <span className="loading-dot" style={{ left: "44%", top: "28%" }} />
          <span className="loading-dot dim" style={{ left: "66%", top: "72%" }} />
          <span className="loading-dot dim" style={{ left: "84%", top: "28%" }} />
        </div>
      </div>

      <div className="glass loading-card">
        <div className="loading-row">
          <span className="skeleton-line w-55" />
        </div>
        <div className="loading-row">
          <span className="skeleton-line w-90" />
        </div>
        <div className="loading-row">
          <span className="skeleton-line w-80" />
        </div>
        <div className="loading-grid">
          <div className="loading-panel">
            <span className="skeleton-line w-30" />
            <span className="skeleton-line w-90" />
            <span className="skeleton-line w-75" />
          </div>
          <div className="loading-panel">
            <span className="skeleton-line w-30" />
            <span className="skeleton-line w-90" />
            <span className="skeleton-line w-60" />
          </div>
        </div>
      </div>
    </motion.div>
  );
}
