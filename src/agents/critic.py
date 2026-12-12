"""Verbatim quote verification (architecture.md §11) — minimal core for now.

The full critic (judge downgrade rules, metrics, LLM second pass) lands with the
judge bit. This module provides the normalisation + substring check that the
timeline relevance panel already uses to guard generated text.
"""
import re
import unicodedata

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
