"""LLM slice generator: idea -> SliceSpec proposal (validated downstream).

Fast tier, strict JSON, one repair retry. On LLM failure, a deterministic
fallback derives keywords from the parsed idea (or raw text) so routing never
hard-fails; validation then decides what can actually be fetched.
"""
import re

from pydantic import ValidationError

from src.config import CFG
from src.llm import extract_json, llm_text, LLMUnavailable
from src.schemas import Idea, SliceSpec
from src.slices.validation import ALLOWED_ARXIV_CATEGORIES

SYSTEM = (
    "You define a data slice for prior-art search over patent and paper corpora. "
    "Propose CPC prefixes at section/class level (e.g. A61B, G06T7, H01M10), not "
    "ultra-specific subclasses. Choose arXiv categories only from the allowed list. "
    "Return ONLY one JSON object, no prose, no markdown."
)


class SliceGeneratorError(RuntimeError):
    pass


def _user_prompt(idea_text: str, idea: Idea | None) -> str:
    context = ""
    if idea is not None:
        feats = "; ".join(f.text for f in idea.features)
        hints = ", ".join(idea.cpc_hints or [])
        context = f"\nParsed features: {feats}\nCPC hints from parser: {hints or '(none)'}"
    return (
        f'Invention idea:\n"""{idea_text}"""{context}\n\n'
        "Return JSON:\n"
        '{"slice_name": "<=6 words", "keywords": ["2-6 search phrases"], '
        '"cpc_prefixes": ["coarse CPC prefixes"], '
        f'"arxiv_categories": [only from: {", ".join(sorted(ALLOWED_ARXIV_CATEGORIES))}], '
        '"year_min": 2013, "year_max": 2018, "countries": ["US"], '
        '"max_patents": 5000, "max_papers": 2000, "sources": ["hupd", "arxiv"]}\n'
        "Rules: 2-6 keywords, 1-8 CPC prefixes, 0-5 arXiv categories. "
        "Prefer patent years 2004-2018 (HUPD coverage)."
    )


def generate_slice_spec(idea_text: str, idea: Idea | None = None) -> SliceSpec:
    user = _user_prompt(idea_text, idea)
    last_error: Exception | None = None
    for _attempt in range(2):
        try:
            text, _model = llm_text(SYSTEM, user, tier="fast", max_tokens=2500)
            return SliceSpec.model_validate(extract_json(text))
        except LLMUnavailable as exc:
            raise SliceGeneratorError(f"LLM unavailable: {exc}") from exc
        except Exception as exc:
            last_error = exc
            detail = exc.args[0] if isinstance(exc, ValidationError) and exc.args else str(exc)
            user += (f"\n\nYour previous reply was invalid: {str(detail)[:500]}. "
                     "Return ONLY corrected JSON.")
    raise SliceGeneratorError(f"slice generation failed after repair retry: {last_error}")


def fallback_slice_spec(idea_text: str, idea: Idea | None = None) -> SliceSpec:
    """Deterministic spec when the LLM is unavailable: keywords from the idea."""
    phrases: list[str] = []
    if idea is not None:
        phrases += [f.text for f in idea.features]
        phrases += [q.text for q in idea.queries[:3]]
    phrases.append(" ".join(idea_text.split())[:120])
    keywords = [p for p in dict.fromkeys(p.strip() for p in phrases if p.strip())][:6]
    if not keywords:
        keywords = [" ".join(re.findall(r"[A-Za-z]+", idea_text)[:6]) or "invention"]
    hints = []
    if idea is not None and idea.cpc_hints:
        hints = [re.sub(r"[\s/]", "", h).upper() for h in idea.cpc_hints]
    return SliceSpec(
        slice_name="idea slice",
        keywords=keywords,
        cpc_prefixes=hints[:8],
        arxiv_categories=[],
        year_min=2013,
        year_max=2018,
        countries=["US"],
        max_patents=CFG.slice_max_patents,
        max_papers=CFG.slice_max_papers,
        sources=["hupd", "arxiv"],
    )


def generate_slice_or_fallback(idea_text: str, idea: Idea | None = None) -> tuple[SliceSpec, bool]:
    """Returns (spec, used_fallback)."""
    try:
        return generate_slice_spec(idea_text, idea), False
    except SliceGeneratorError:
        return fallback_slice_spec(idea_text, idea), True
