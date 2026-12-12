"""The critic — verbatim trust layer (architecture.md §11).

Programmatic check first: a covered/partial quote must appear verbatim
(after normalisation) in the named document field, else it is downgraded to
``not_supported``. An optional borderline LLM second pass can rescue a label
when the closest *real* source span supports it — it can never invent a quote.
Full judge-verification, downgrade rules, and metrics.
"""
import logging
import re
import unicodedata

from rapidfuzz import fuzz

from src.config import CFG
from src.schemas import Candidate, CriticResult, Idea, OverlapJudgement, QuoteCheck

log = logging.getLogger(__name__)
MIN_QUOTE_CHARS = 20


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    s = (s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
           .replace("–", "-").replace("—", "-"))
    return re.sub(r"\s+", " ", s).lower().strip()


def _quote_ok(normalised_quote: str, normalised_doc: str) -> bool:
    q = normalised_quote.strip(" .,:;")
    if len(q) < MIN_QUOTE_CHARS:
        return False
    if "..." in q:  # every part must appear, in order
        pos = 0
        for part in (p.strip() for p in q.split("...")):
            if len(part) < MIN_QUOTE_CHARS:
                return False
            idx = normalised_doc.find(part, pos)
            if idx < 0:
                return False
            pos = idx + len(part)
        return True
    return q in normalised_doc


def quote_found(quote: str, texts) -> bool:
    """True iff the (normalised) quote appears verbatim in any of the texts."""
    doc = " \n ".join(normalize_text(t) for t in texts)
    return _quote_ok(normalize_text(quote), doc)


def verified_quotes(quotes, texts) -> list[str]:
    """Keep only quotes that verify, preserving order, dropping duplicates."""
    doc = " \n ".join(normalize_text(t) for t in texts)
    out: list[str] = []
    for q in quotes or []:
        if q and q not in out and _quote_ok(normalize_text(q), doc):
            out.append(q)
    return out


def _fields(cand: Candidate) -> list[tuple[str, str]]:
    fields = [("title", cand.title or ""), ("abstract", cand.abstract or "")]
    if cand.first_claim:
        fields.append(("first_claim", cand.first_claim))
    return fields


def _best_fuzzy(quote: str, cand: Candidate) -> float:
    if not quote:
        return 0.0
    q = normalize_text(quote)
    return max((fuzz.partial_ratio(q, normalize_text(t)) for _, t in _fields(cand)), default=0.0)


def closest_span(quote: str, cand: Candidate) -> str:
    """The real source span closest to `quote` (original words, best fuzzy window)."""
    q_norm = normalize_text(quote)
    q_words = q_norm.split()
    best, best_score = "", -1.0
    for _name, text in _fields(cand):
        words = (text or "").split()
        for wlen in range(max(1, len(q_words) - 3), len(q_words) + 4):
            if wlen > len(words):
                continue
            for i in range(len(words) - wlen + 1):
                window = " ".join(words[i:i + wlen])
                score = fuzz.ratio(q_norm, normalize_text(window))
                if score > best_score:
                    best, best_score = window, score
    return best


def second_pass_supports(feature_text: str, label: str, span: str) -> bool:
    """Optional borderline rescue: does the real span support this label? (fast tier)"""
    from src.llm import extract_json, llm_text, LLMUnavailable
    try:
        text, _model = llm_text(
            system="You answer whether a source text supports a feature label. "
                   "Use only the source text. Return ONLY JSON.",
            user=(f"Feature: {feature_text}\nSource text: «{span}»\n"
                  f"Does this source text support the label '{label}' for this feature? "
                  'Answer JSON {"supports": true|false}.'),
            tier="fast", max_tokens=2000)
        return bool(extract_json(text).get("supports"))
    except Exception:
        return False


def verify(idea: Idea, cand: Candidate, judgement: OverlapJudgement,
           use_llm_second_pass: bool | None = None,
           fuzzy_borderline: float | None = None) -> CriticResult:
    """Verify every judgement's quote; downgrade failures to not_supported."""
    if use_llm_second_pass is None:
        use_llm_second_pass = CFG.use_llm_second_pass
    if fuzzy_borderline is None:
        fuzzy_borderline = CFG.fuzzy_borderline

    feature_text = {f.id: f.text for f in idea.features}
    by_id: dict[str, object] = {}
    if judgement.doc_id != cand.doc_id:
        log.warning("critic: wrong doc_id %s for %s; all judgements dropped",
                    judgement.doc_id, cand.doc_id)
    else:
        for fj in judgement.judgements:
            if fj.feature_id not in feature_text:
                log.warning("critic: unknown feature_id %s for %s; dropped",
                            fj.feature_id, cand.doc_id)
            elif fj.feature_id in by_id:
                log.warning("critic: duplicate feature_id %s for %s; dropped",
                            fj.feature_id, cand.doc_id)
            else:
                by_id[fj.feature_id] = fj

    fields = _fields(cand)
    norm_fields = {name: normalize_text(t) for name, t in fields}
    checks: list[QuoteCheck] = []
    for fid in feature_text:
        fj = by_id.get(fid)
        if fj is None:
            log.warning("critic: missing_feature %s for %s", fid, cand.doc_id)
            checks.append(QuoteCheck(feature_id=fid, original_label="not_covered",
                                     final_label="not_covered", quote=None,
                                     status="no_quote_needed"))
            continue
        if fj.label == "not_covered":
            checks.append(QuoteCheck(feature_id=fid, original_label=fj.label,
                                     final_label="not_covered", quote=fj.quote,
                                     status="no_quote_needed"))
            continue

        quote = fj.quote or ""
        q_norm = normalize_text(quote)
        named = fj.field if fj.field in norm_fields else None
        found_named = bool(named and _quote_ok(q_norm, norm_fields[named]))
        found_field = named if found_named else next(
            (name for name, t in norm_fields.items() if _quote_ok(q_norm, t)), None)
        if found_field:
            wrong = found_field != named
            if wrong:
                log.warning("critic: wrong_field quote for %s/%s in %s, named %s",
                            cand.doc_id, fid, found_field, named)
            checks.append(QuoteCheck(feature_id=fid, original_label=fj.label,
                                     final_label=fj.label, quote=quote, status="ok",
                                     wrong_field=wrong))
            continue

        score = _best_fuzzy(quote, cand)
        if use_llm_second_pass and score >= fuzzy_borderline:
            span = closest_span(quote, cand)
            if span and second_pass_supports(feature_text[fid], fj.label, span):
                checks.append(QuoteCheck(feature_id=fid, original_label=fj.label,
                                         final_label=fj.label, quote=span,
                                         status="rescued_by_llm", fuzzy_score=float(score)))
                continue
        log.warning("critic: quote failed for %s/%s (fuzzy=%.1f) -> not_supported",
                    cand.doc_id, fid, score)
        checks.append(QuoteCheck(feature_id=fid, original_label=fj.label,
                                 final_label="not_supported", quote=fj.quote,
                                 status="failed", fuzzy_score=float(score)))
    return CriticResult(doc_id=cand.doc_id, checks=checks)


def compute_metrics(pairs: list[tuple[Candidate, CriticResult]]) -> dict:
    """Quote-fail rates before/after the critic (architecture.md §11.4)."""
    checks = [c for _cand, res in pairs for c in res.checks]
    by_doc = {cand.doc_id: cand for cand, _res in pairs}
    quotes_total = sum(1 for c in checks if c.original_label in ("covered", "partial"))
    failed_raw = sum(1 for c in checks if c.status in ("failed", "rescued_by_llm"))
    final_quotes = sum(1 for c in checks if c.final_label in ("covered", "partial"))
    still_bad = 0
    for cand, res in pairs:
        texts = [t for _n, t in _fields(cand)]
        for c in res.checks:
            if c.final_label in ("covered", "partial") and not quote_found(c.quote or "", texts):
                still_bad += 1
    return {
        "quotes_total": quotes_total,
        "quotes_failed_raw": failed_raw,
        "quote_fail_rate_before": (failed_raw / quotes_total) if quotes_total else 0.0,
        "quotes_rescued_by_llm": sum(1 for c in checks if c.status == "rescued_by_llm"),
        "labels_downgraded_not_supported": sum(1 for c in checks if c.final_label == "not_supported"),
        "wrong_field": sum(1 for c in checks if c.wrong_field),
        "final_quotes": final_quotes,
        "quote_fail_rate_after": (still_bad / final_quotes) if final_quotes else 0.0,
        "still_bad_final_quotes": still_bad,
    }
