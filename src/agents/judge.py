"""Overlap judge (architecture.md §8.3): per-feature labels + verbatim quotes.

One structured fast-tier call per document covers all features. The judge's
quotes are *claims* — the critic (§11) verifies them before anything is shown.
"""
from pydantic import ValidationError

from src.llm import extract_json, llm_text, LLMUnavailable
from src.schemas import Candidate, Idea, OverlapJudgement

SYSTEM = (
    "You compare an invention's features with ONE document. Judge only from the "
    "text given. Return ONLY JSON. Labels: covered = the document clearly describes "
    "this feature; partial = describes something similar or part of it; not_covered = "
    "not described. For covered or partial you MUST give quote: 8-40 words copied "
    "EXACTLY, character for character, from the title, abstract or first claim, and "
    "name that field. Never paraphrase inside quote. If you cannot find such a quote, "
    "use not_covered."
)


class JudgeError(RuntimeError):
    pass


def _user_prompt(idea: Idea, cand: Candidate) -> str:
    features = "\n".join(f"{f.id}: {f.text}" for f in idea.features)
    return (
        f"FEATURES:\n{features}\n\n"
        f"DOCUMENT {cand.doc_id} ({cand.source_type})\n"
        f"TITLE: {cand.title}\n"
        f"ABSTRACT: {cand.abstract}\n"
        f"FIRST CLAIM: {cand.first_claim or 'n/a'}\n\n"
        f'Return JSON: {{"doc_id": "{cand.doc_id}", "judgements": ['
        '{"feature_id": "f1", "label": "covered|partial|not_covered", '
        '"quote": "... or null", "field": "title|abstract|first_claim|null"}]}\n'
        "One entry per feature, in order."
    )


def judge(idea: Idea, cand: Candidate) -> OverlapJudgement:
    """Judge one candidate against all features; one repair retry, then JudgeError."""
    user = _user_prompt(idea, cand)
    last_error: Exception | None = None
    for _attempt in range(2):
        try:
            text, _model = llm_text(SYSTEM, user, tier="fast", max_tokens=3000)
            return OverlapJudgement.model_validate(extract_json(text))
        except LLMUnavailable as exc:
            raise JudgeError(f"LLM unavailable: {exc}") from exc
        except Exception as exc:  # invalid JSON / schema violation -> repair once
            last_error = exc
            detail = exc.args[0] if isinstance(exc, ValidationError) and exc.args else str(exc)
            user += (f"\n\nYour previous reply was invalid: {str(detail)[:500]}. "
                     "Return ONLY corrected JSON.")
    raise JudgeError(f"judge failed after repair retry for {cand.doc_id}: {last_error}")
