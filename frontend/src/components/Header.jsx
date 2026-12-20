import { Waypoints } from "lucide-react";

const STATUS = {
  ready: { label: "Engine ready", tone: "ok" },
  building: { label: "Building corpus", tone: "warn" },
  waiting: { label: "Connecting", tone: "idle" },
  error: { label: "Setup failed", tone: "bad" },
};

export default function Header({ backendReady }) {
  const s = STATUS[backendReady] || STATUS.waiting;
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="brand">
          <div className="brand-mark">
            <Waypoints size={18} strokeWidth={2.3} />
          </div>
          <span className="brand-name">PriorGraph</span>
          <span className="brand-sub">Prior-Art Explorer</span>
        </div>
        <div className={`status-pill ${s.tone}`} role="status" aria-live="polite">
          <span className="status-dot" aria-hidden="true" />
          {s.label}
        </div>
      </div>
    </header>
  );
}
