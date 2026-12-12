"""Report writer (architecture.md §8.5): three sections, strict division of labour.

Section 1 (evidence table) and the open-space feature list are built by CODE from
critic-verified results — the LLM never touches quotes. The strong tier writes
only sections 2-3 prose from verified evidence; unknown [doc_id] citations are
stripped sentence-wise. Any writer failure degrades to a deterministic template.
The disclaimer is appended by code, always.
"""
import re

from pydantic import BaseModel, ValidationError

from src.llm import extract_json, llm_text, LLMUnavailable
from src.schemas import Candidate, CriticResult, Idea, Report, TableRow

DISCLAIMER = (
    "Exploration only, not legal advice: this report is not a patentability or "
    "novelty opinion, and absence of coverage means only that nothing was found "
    "in this corpus."
)

SYSTEM = (
    "You write a short, plain-English prior-art exploration summary. You are not a "
    "lawyer; never say whether the idea is novel or patentable. Use ONLY the material "
    "below. Cite documents as [doc_id]. Mention a method, tool or dataset only if it "
    "is named in the material. Return ONLY JSON."
)


class _WriterOutput(BaseModel):
    related_work_markdown: str
    open_space_markdown: str
    cited_doc_ids: list[str] = []


def _section1_rows(idea: Idea, results: list[tuple[Candidate, CriticResult]]) -> list[TableRow]:
    feature_text = {f.id: f.text for f in idea.features}
    rows: list[TableRow] = []
    for cand, result in results:
        for chk in result.checks:
            if chk.final_label in ("covered", "partial") and chk.quote:
                rows.append(TableRow(
                    feature_id=chk.feature_id,
                    feature=feature_text.get(chk.feature_id, chk.feature_id),
                    doc_id=cand.doc_id,
                    title=cand.title,
                    source_type=cand.source_type,
                    label=chk.final_label,  # type: ignore[arg-type]
                    quote=chk.quote,
                    url=cand.url,
                ))
    return rows


def _open_space(idea: Idea, rows: list[TableRow]) -> list[str]:
    covered = {r.feature_id for r in rows}
    return [f.id for f in idea.features if f.id not in covered]


def _strip_unknown_citations(markdown: str, allowed: set[str]) -> str:
    """Drop any line citing a doc_id that was not in the supplied material."""
    kept = []
    for line in markdown.splitlines():
        cited = re.findall(r"\[([A-Za-z0-9:_-]+)\]", line)
        if any(c not in allowed for c in cited):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def template_report(idea: Idea, results: list[tuple[Candidate, CriticResult]]) -> Report:
    """Deterministic fallback: code-built section 1 + listed sections 2-3."""
    rows = _section1_rows(idea, results)
    open_ids = _open_space(idea, rows)
    feature_text = {f.id: f.text for f in idea.features}
    related_lines = []
    for cand, _res in results[:5]:
        link = f"[link]({cand.url})" if cand.url else "no link"
        related_lines.append(f"- {cand.title} ({cand.doc_id}, {link})")
    if not related_lines:
        related_lines.append("- No retrieved documents to list.")
    if open_ids:
        open_lines = "\n".join(f"- {fid}: {feature_text.get(fid, fid)}" for fid in open_ids)
        open_md = ("These features had no verified coverage in the judged results. "
                   "That may mean open space — or just vocabulary/coverage limits:\n" + open_lines)
    else:
        open_md = "Every feature had some verified coverage in the judged results."
    return Report(
        possibly_patented_or_published=rows,
        related_work_markdown="\n".join(related_lines),
        open_space=open_ids,
        open_space_markdown=open_md,
        disclaimer=DISCLAIMER,
        cited_doc_ids=[c.doc_id for c, _r in results[:5]],
    )


def _materials(idea: Idea, results, rows: list[TableRow], open_ids: list[str]) -> str:
    feature_text = {f.id: f.text for f in idea.features}
    overlaps = "\n".join(
        f"{r.feature_id} | {r.doc_id} | {r.label} | {r.quote}" for r in rows) or "(none)"
    docs = "\n".join(
        f"{c.doc_id} | {c.title} | {(c.abstract or '')[:400]}" for c, _r in results) or "(none)"
    open_text = "\n".join(f"{fid}: {feature_text.get(fid, fid)}" for fid in open_ids) or "(none)"
    return (
        f"IDEA: {idea.title} - {idea.summary}\n"
        f"FEATURES: {feature_text}\n"
        f"VERIFIED OVERLAPS:\n{overlaps}\n\n"
        f"RETRIEVED DOCUMENTS:\n{docs}\n\n"
        f"FEATURES WITH NO COVERAGE:\n{open_text}\n\n"
        'Return JSON: {"related_work_markdown": "...", "open_space_markdown": "...", '
        '"cited_doc_ids": ["..."]}'
    )


def write_report(idea: Idea, results: list[tuple[Candidate, CriticResult]]) -> Report:
    rows = _section1_rows(idea, results)
    open_ids = _open_space(idea, rows)
    allowed = {c.doc_id for c, _r in results}
    user = _materials(idea, results, rows, open_ids)

    for tier in ("strong", "fast"):  # strong preferred; fast is the free-tier fallback
        prompt = user
        for _attempt in range(2):
            try:
                text, _model = llm_text(SYSTEM, prompt, tier=tier, max_tokens=2500)
                out = _WriterOutput.model_validate(extract_json(text))
                cited = [c for c in out.cited_doc_ids if c in allowed]
                return Report(
                    possibly_patented_or_published=rows,
                    related_work_markdown=_strip_unknown_citations(out.related_work_markdown, allowed),
                    open_space=open_ids,
                    open_space_markdown=_strip_unknown_citations(out.open_space_markdown, allowed),
                    disclaimer=DISCLAIMER,
                    cited_doc_ids=cited,
                )
            except LLMUnavailable:
                break  # try next tier
            except Exception as exc:  # invalid JSON/schema -> one repair retry
                detail = exc.args[0] if isinstance(exc, ValidationError) and exc.args else str(exc)
                prompt = user + (f"\n\nYour previous reply was invalid: {str(detail)[:400]}. "
                                 "Return ONLY corrected JSON.")
    return template_report(idea, results)
