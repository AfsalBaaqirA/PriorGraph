import { useEffect, useRef, useState } from "react";
import { Check, Copy, Lightbulb, Link2, Loader2, Search } from "lucide-react";

export default function ExploreForm({
  idea,
  setIdea,
  useExpansion,
  setUseExpansion,
  busy,
  disabled,
  onSubmit,
  runToken,
}) {
  const [copied, setCopied] = useState(false);
  const copyTimer = useRef(null);
  const len = idea.trim().length;

  useEffect(() => () => clearTimeout(copyTimer.current), []);

  const copyShare = async () => {
    try {
      await navigator.clipboard.writeText(
        `${window.location.origin}${window.location.pathname}?run=${runToken}`,
      );
      setCopied(true);
      clearTimeout(copyTimer.current);
      copyTimer.current = setTimeout(() => setCopied(false), 1600);
    } catch {
      /* clipboard unavailable */
    }
  };

  return (
    <form className="glass explore" onSubmit={onSubmit}>
      <div className="explore-head">
        <label className="field-label" htmlFor="idea">
          <Lightbulb size={16} />
          Describe your invention idea
        </label>
        <span className={`char-count ${len >= 20 ? "ok" : ""}`}>
          {len < 20 ? `${len} / 20 min` : `${len} characters`}
        </span>
      </div>
      <textarea
        id="idea"
        rows={4}
        value={idea}
        onChange={(e) => setIdea(e.target.value)}
        placeholder="e.g. A wearable patch that measures sweat conductivity and warns when hydration drops…"
      />
      <div className="explore-row">
        <label className="toggle">
          <input
            type="checkbox"
            checked={useExpansion}
            onChange={(e) => setUseExpansion(e.target.checked)}
          />
          <span className="toggle-track" aria-hidden="true" />
          <span>AI query expansion</span>
        </label>
        <button className="btn-primary" type="submit" disabled={!!busy || disabled}>
          {busy ? <Loader2 size={16} className="spin" /> : <Search size={16} />}
          {busy || "Explore prior art"}
        </button>
      </div>
      {runToken && (
        <div className="share-row">
          <Link2 size={13} />
          <span>Share this run</span>
          <code>?run={runToken}</code>
          <button
            type="button"
            className="icon-btn"
            onClick={copyShare}
            title="Copy share link"
            aria-label="Copy share link"
          >
            {copied ? <Check size={13} /> : <Copy size={13} />}
          </button>
          <span>· no login · stored 30 days</span>
        </div>
      )}
    </form>
  );
}
