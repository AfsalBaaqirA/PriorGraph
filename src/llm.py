"""LLM layer (architecture.md §10): provider chains via the OpenAI SDK.

All providers are OpenAI-compatible; only ``base_url``/key/model differ.
Defaults target OpenRouter free-tier models (``:free``) configured in ``.env``
(``FAST_CHAIN`` / ``STRONG_CHAIN``); the same code path serves stronger models
later by changing the chain. Every successful call is cached in SQLite keyed by
model+prompt, 429s cool a provider down and fall through to the next entry,
and invalid JSON gets one repair retry on the same model.
"""
import hashlib
import json
import os
import re
import time

from openai import OpenAI

from src.config import load_env_file
from src.db import connect_db, get_llm_cache, log_llm_call, set_llm_cache

SUMMARY_PROMPT_VERSION = "v1"
RELEVANCE_PROMPT_VERSION = "v1"

PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
}
_cooldown_until: dict[str, float] = {}


class LLMUnavailable(RuntimeError):
    pass


def parse_chain(raw: str) -> list[tuple[str, str]]:
    """`provider:model,provider:model:free,...` -> [(provider, model), ...]."""
    out = []
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if ":" not in entry:
            continue
        provider, model = entry.split(":", 1)
        provider, model = provider.strip().lower(), model.strip()
        if provider in PROVIDERS and model:
            out.append((provider, model))
    return out


def available_chain(tier: str) -> list[tuple[str, str, str, str]]:
    """[(provider, model, base_url, api_key)] for configured entries with keys."""
    load_env_file()
    raw = os.environ.get("FAST_CHAIN" if tier == "fast" else "STRONG_CHAIN", "")
    chain = []
    for provider, model in parse_chain(raw):
        base_url, key_env = PROVIDERS[provider]
        api_key = os.environ.get(key_env, "")
        if api_key:
            chain.append((provider, model, base_url, api_key))
    return chain


def _cache_key(model: str, system: str, user: str, max_tokens: int) -> str:
    return hashlib.sha256(f"{model}\n{system}\n{user}\n{max_tokens}".encode()).hexdigest()


def extract_json(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in response")
    return json.loads(text[start:end + 1])


def llm_text(system: str, user: str, tier: str = "fast",
             max_tokens: int = 800) -> tuple[str, str]:
    """Call the tier's chain with cache + fallback. Returns (text, model_used)."""
    chain = available_chain(tier)
    if not chain:
        raise LLMUnavailable(
            f"no {tier}-tier provider configured (set {'FAST_CHAIN' if tier=='fast' else 'STRONG_CHAIN'} "
            f"and its API key in .env)")
    errors: list[str] = []
    conn = connect_db()
    try:
        for provider, model, base_url, api_key in chain:
            cooldown_key = f"{provider}:{model}"  # per-model: one model's 429 must not block sibling models
            if time.monotonic() < _cooldown_until.get(cooldown_key, 0):
                errors.append(f"{provider}/{model}: cooling down after rate limit")
                continue
            key = _cache_key(model, system, user, max_tokens)
            hit = get_llm_cache(conn, key)
            if hit is not None:
                log_llm_call(conn, key, provider, model, tier, "hit")
                return hit, model
            headers = ({"HTTP-Referer": "http://localhost:8501", "X-Title": "PriorGraph"}
                       if provider == "openrouter" else None)
            client = OpenAI(api_key=api_key, base_url=base_url, default_headers=headers)
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": user}]
            # Retry budget escalates: reasoning models return empty content when
            # thinking tokens eat a small max_tokens, so attempt 2 gets more room.
            budgets = (max_tokens, min(max(max_tokens * 3, 2500), 6000))
            for attempt, budget in enumerate(budgets):
                try:
                    resp = client.chat.completions.create(
                        model=model, messages=messages, temperature=0,
                        max_tokens=budget)
                    content = (resp.choices[0].message.content or "").strip()
                except Exception as exc:  # 429 / timeout / network: fall through chain
                    msg = f"{provider}/{model}: {type(exc).__name__}"
                    if "429" in str(exc) or "rate" in str(exc).lower():
                        _cooldown_until[cooldown_key] = time.monotonic() + 60
                        msg += " (rate-limited, cooling down)"
                    errors.append(msg)
                    log_llm_call(conn, key, provider, model, tier, "error", msg)
                    break
                if content:
                    set_llm_cache(conn, key, model, provider, content)
                    log_llm_call(conn, key, provider, model, tier, "ok")
                    return content, model
                messages = messages + [
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "Your reply was empty. Return ONLY the requested output."}]
                if attempt == 0:
                    errors.append(f"{provider}/{model}: empty response")
                log_llm_call(conn, key, provider, model, tier, "invalid_json", "empty")
    finally:
        conn.close()
    raise LLMUnavailable("all providers failed: " + "; ".join(dict.fromkeys(errors))[:800])


def _doc_text(doc: dict) -> str:
    parts = [f"TITLE: {doc.get('title', '')}",
             f"DATE: {doc.get('date', '')}  SOURCE: {doc.get('source', '')}"]
    if doc.get("abstract"):
        parts.append(f"ABSTRACT: {doc['abstract'][:4000]}")
    if doc.get("first_claim"):
        parts.append(f"FIRST CLAIM: {doc['first_claim'][:2000]}")
    return "\n".join(parts)


def generate_summary(doc: dict) -> tuple[str, str]:
    """Plain-English summary of one document. Globally cacheable by doc_id."""
    text, model = llm_text(
        system="You summarize one patent or research paper abstract for an inventor. "
               "Use only the text given. Plain English, no legal conclusions.",
        user=("Summarize this in a short paragraph plus 3 bullet points on its "
              "method and key ideas:\n\n" + _doc_text(doc)),
        tier="fast", max_tokens=2500)
    return text, model


def generate_relevance(idea_text: str, doc: dict) -> tuple[str, list[str], str]:
    """How the document relates to the user's idea. Returns (markdown, quotes, model).

    Quotes must be verbatim copies from the document text; the caller verifies
    them with the critic before caching/displaying.
    """
    text, model = llm_text(
        system="You explain how one document relates to an invention idea. "
               "Use only the text given. Return ONLY JSON.",
        user=(
            f"USER IDEA:\n\"\"\"{idea_text[:2000]}\"\"\"\n\nDOCUMENT:\n{_doc_text(doc)}\n\n"
            'Return JSON: {"markdown": "<2-3 short paragraphs: how this aligns with the '
            'idea and how it could help the inventor>", "quotes": ["<short verbatim quote '
            'from the document, copied exactly, 8-40 words>", ...]}'),
        tier="fast", max_tokens=3000)
    try:
        data = extract_json(text)
        markdown = str(data.get("markdown", "")).strip()
        quotes = [str(q).strip() for q in data.get("quotes", []) if str(q).strip()][:3]
    except Exception:
        markdown, quotes = text, []
    return markdown, quotes, model
