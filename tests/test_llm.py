"""LLM layer: empty-response budget escalation + honest cooldown reporting (stub client)."""
import time
import uuid

import pytest

from src import llm as llm_mod
from src.llm import LLMUnavailable, generate_relevance, generate_summary, llm_text

DOC = {"title": "T", "abstract": "A wearable patch measures sweat conductivity.",
       "first_claim": "", "date": "2017-01-01", "source": "hupd"}


class _Msg:
    def __init__(self, content):
        self.content = content


class _Resp:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


def _fake_factory(responses, budgets):
    class FakeCompletions:
        def create(self, **kwargs):
            budgets.append(kwargs.get("max_tokens"))
            content = responses.pop(0) if responses else ""
            return _Resp(content)

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = type("C", (), {"completions": FakeCompletions()})()

    return FakeOpenAI


@pytest.fixture(autouse=True)
def _chain_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("FAST_CHAIN", "openrouter:model-a:free,openrouter:model-b:free")
    monkeypatch.setattr(llm_mod, "_cooldown_until", {})


def test_empty_response_escalates_budget(monkeypatch):
    budgets = []
    monkeypatch.setattr(llm_mod, "OpenAI", _fake_factory(["", "OK"], budgets))
    text, model = llm_text("sys", f"user-{uuid.uuid4()}", tier="fast", max_tokens=700)
    assert text == "OK" and model == "model-a:free"
    assert budgets == [700, 2500]  # second attempt gets the escalated budget


def test_cooldown_models_reported_not_silent(monkeypatch):
    for m in ("model-a:free", "model-b:free"):
        llm_mod._cooldown_until[f"openrouter:{m}"] = time.monotonic() + 60
    with pytest.raises(LLMUnavailable) as exc:
        llm_text("sys", f"user-{uuid.uuid4()}", tier="fast", max_tokens=100)
    msg = str(exc.value)
    assert "cooling down" in msg and "model-a" in msg and "model-b" in msg


def test_summary_and_relevance_budgets(monkeypatch):
    seen = {}

    def fake_llm_text(system, user, tier="fast", max_tokens=800):
        seen["max_tokens"] = max_tokens
        return '{"markdown": "rel", "quotes": ["q"]}', "stub-model"

    monkeypatch.setattr(llm_mod, "llm_text", fake_llm_text)
    generate_summary(DOC)
    assert seen["max_tokens"] >= 2500
    generate_relevance("my idea", DOC)
    assert seen["max_tokens"] >= 2500
