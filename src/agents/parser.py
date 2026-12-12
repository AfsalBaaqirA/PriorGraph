"""Idea parser (architecture.md §8.1): idea text -> Idea (features + queries).

Fast tier, temperature 0 (inside llm_text), strict JSON validated by Pydantic.
One repair retry carrying the validation error; after that, callers can fall
back to ``raw_query`` (retrieval over the raw text, no expansion) — which is
also the no-expansion ablation arm for evaluation.
"""
from pydantic import ValidationError

from src.llm import extract_json, llm_text, LLMUnavailable
from src.schemas import Feature, Idea, Query

SYSTEM = (
    "You prepare an invention description for a prior-art search. Use only what "
    "the user wrote; never add features. Return ONLY one JSON object, no prose, "
    "no markdown."
)
USER_TEMPLATE = '''Invention description:
"""{idea_text}"""
Return JSON:
{{"title": "<=10 words",
 "summary": "1-3 plain sentences",
 "features": [{{"id": "f1", "text": "one atomic technical feature"}}],
 "queries": [{{"text": "...", "style": "plain|synonym|patent_style"}}],
 "cpc_hints": ["optional CPC codes, or omit"]}}
Rules: 3-6 features, each a single technical element or step. 6-10 queries: include plain wording,
synonyms, and patent-style wording (e.g. "a system comprising ... configured to ...").'''


class ParserError(RuntimeError):
    pass


def parse_idea(idea_text: str) -> Idea:
    """Parse with the fast LLM; one repair retry, then ParserError."""
    user = USER_TEMPLATE.format(idea_text=idea_text)
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            text, _model = llm_text(SYSTEM, user, tier="fast", max_tokens=4000)
            return Idea.model_validate(extract_json(text))
        except (LLMUnavailable) as exc:
            raise ParserError(f"LLM unavailable: {exc}") from exc
        except Exception as exc:  # invalid JSON / schema violation -> repair once
            last_error = exc
            detail = exc.args[0] if isinstance(exc, ValidationError) and exc.args else str(exc)
            user += (f"\n\nYour previous reply was invalid: {str(detail)[:500]}. "
                     "Return ONLY corrected JSON.")
    raise ParserError(f"parser failed after repair retry: {last_error}")


def raw_query(idea_text: str) -> Idea:
    """No-LLM fallback / no-expansion arm: the raw text as a single query.

    Built via model_construct because the feature-less fallback intentionally
    does not meet the parser-output schema bounds (3-6 features); downstream
    retrieval only needs queries + summary.
    """
    text = " ".join(idea_text.split())
    title = " ".join(text.split()[:10])
    return Idea.model_construct(
        title=title,
        summary=text[:500],
        features=[],
        queries=[Query(text=text, style="plain")],
        cpc_hints=None,
    )


def parse_idea_or_raw(idea_text: str) -> tuple[Idea, bool]:
    """Parse if possible; otherwise raw-query fallback. Returns (idea, used_fallback)."""
    try:
        return parse_idea(idea_text), False
    except ParserError:
        return raw_query(idea_text), True
