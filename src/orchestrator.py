"""Orchestrator (architecture.md §8.6): parse -> retrieve -> judge -> verify -> write.

Each stage degrades gracefully instead of raising into the UI: parser failure
falls back to raw queries, a failing judge skips that document (counted), and
writer failure falls back to the template report. Runs are stored hashed
(idea text itself is never persisted by the orchestrator).
"""
import hashlib
import logging
import uuid
from dataclasses import dataclass, field

from src.agents.critic import compute_metrics, verify
from src.agents.judge import JudgeError, judge
from src.agents.parser import parse_idea_or_raw, raw_query
from src.agents.writer import template_report, write_report
from src.config import CFG
from src.db import connect_db, create_run
from src.schemas import Candidate, CriticResult, Idea, Report

log = logging.getLogger(__name__)
_RETRIEVER = None


@dataclass
class RunOutcome:
    report: Report
    run_token: str
    idea: Idea
    metrics: dict = field(default_factory=dict)
    parse_fallback: bool = False
    skipped_judge: int = 0


def _get_retriever():
    global _RETRIEVER
    if _RETRIEVER is None:
        from src.agents.retriever import Retriever
        _RETRIEVER = Retriever()
    return _RETRIEVER


def _store_run(run_token: str, idea_text: str, idea: Idea, report: Report,
               metrics: dict) -> None:
    try:
        idea_hash = hashlib.sha256(" ".join(idea_text.lower().split()).encode()).hexdigest()
        payload = {
            "kind": "report",
            "idea": idea.model_dump(),
            "report": report.model_dump(),
            "metrics": metrics,
        }
        conn = connect_db()
        create_run(conn, run_token, idea_hash, [payload])
        conn.close()
    except Exception:
        log.warning("orchestrator: failed to store run", exc_info=True)


def run_detailed(idea_text: str, *, expansion: bool = True, live: bool = False,
                 retriever=None) -> RunOutcome:
    if expansion:
        idea, parse_fb = parse_idea_or_raw(idea_text)
    else:
        idea, parse_fb = raw_query(idea_text), False

    retriever = retriever or _get_retriever()
    top = retriever.search(idea, live=live)

    pairs: list[tuple[Candidate, CriticResult]] = []
    skipped = 0
    if idea.features:  # nothing to judge without features (raw-query fallback)
        judged = [c for st in ("patent", "paper") for c in top.get(st, [])[: CFG.n_judge_per_type]]
        for cand in judged:
            try:
                pairs.append((cand, verify(idea, cand, judge(idea, cand))))
            except JudgeError:
                skipped += 1
                log.warning("orchestrator: judge failed for %s; skipped", cand.doc_id)
            except Exception:
                skipped += 1
                log.warning("orchestrator: judge/verify failed for %s; skipped", cand.doc_id,
                            exc_info=True)

    try:
        report = write_report(idea, pairs)
    except Exception:
        log.warning("orchestrator: writer failed; template report", exc_info=True)
        report = template_report(idea, pairs)

    metrics = {**compute_metrics(pairs), "skipped_judge": skipped,
               "parse_fallback": parse_fb, "n_judged": len(pairs)}
    run_token = uuid.uuid4().hex
    _store_run(run_token, idea_text, idea, report, metrics)
    return RunOutcome(report=report, run_token=run_token, idea=idea,
                      metrics=metrics, parse_fallback=parse_fb, skipped_judge=skipped)


def run(idea_text: str, *, expansion: bool = True, live: bool = False) -> Report:
    return run_detailed(idea_text, expansion=expansion, live=live).report


def _print_report(outcome: RunOutcome) -> None:
    r = outcome.report
    print(f"Idea: {outcome.idea.title}")
    if outcome.parse_fallback:
        print("[parser unavailable — raw-text search used]")
    print(f"\n## 1. Possibly already patented or published ({len(r.possibly_patented_or_published)} verified overlaps)")
    for row in r.possibly_patented_or_published:
        print(f"- [{row.label}] {row.feature_id}: {row.feature}")
        print(f"  {row.doc_id} — {row.title} ({row.url})")
        print(f"  “{row.quote}”")
    print("\n## 2. Related work that could speed you up")
    print(r.related_work_markdown)
    print("\n## 3. Open space")
    print(r.open_space_markdown)
    print(f"\n{r.disclaimer}")
    print(f"\n(run_token={outcome.run_token} metrics={outcome.metrics})")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        raise SystemExit('usage: python -m src.orchestrator "<idea text>"')
    _print_report(run_detailed(" ".join(sys.argv[1:])) )
