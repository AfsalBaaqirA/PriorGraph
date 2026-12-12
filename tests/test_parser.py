"""Parser: valid JSON, repair retry, and raw fallback (LLM stubbed)."""
import json

import pytest

from src.agents import parser as parser_mod
from src.agents.parser import parse_idea, parse_idea_or_raw, raw_query, ParserError

GOOD = json.dumps({
    "title": "Sweat patch hydration alert",
    "summary": "A wearable patch estimates hydration from sweat conductivity and buzzes when low.",
    "features": [
        {"id": "f1", "text": "adhesive skin patch with conductivity electrodes"},
        {"id": "f2", "text": "sweat conductivity sensing"},
        {"id": "f3", "text": "hydration level estimation and haptic threshold alert"},
    ],
    "queries": [
        {"text": "sweat conductivity wearable hydration", "style": "plain"},
        {"text": "electrolyte sensing patch dehydration alert", "style": "synonym"},
        {"text": "a wearable system comprising electrodes configured to estimate hydration",
         "style": "patent_style"},
        {"text": "skin patch perspiration sensor buzzer", "style": "synonym"},
        {"text": "hydration monitoring wearable device", "style": "plain"},
        {"text": "a patch configured to alert a user when sweat electrolyte exceeds a threshold",
         "style": "patent_style"},
    ],
})


def _stub(monkeypatch, responses):
    calls = {"n": 0}
    def fake_llm(system, user, tier="fast", max_tokens=800):
        calls["n"] += 1
        return responses[min(calls["n"] - 1, len(responses) - 1)], "stub-model"
    monkeypatch.setattr(parser_mod, "llm_text", fake_llm)
    return calls


def test_parse_idea_valid(monkeypatch):
    _stub(monkeypatch, [GOOD])
    idea = parse_idea("some idea text here")
    assert idea.title.startswith("Sweat patch")
    assert len(idea.features) == 3 and len(idea.queries) == 6


def test_parse_idea_repairs_once(monkeypatch):
    calls = _stub(monkeypatch, ["not json at all", GOOD])
    idea = parse_idea("some idea text here")
    assert calls["n"] == 2 and idea.features[0].id == "f1"


def test_parse_idea_fails_after_repair(monkeypatch):
    _stub(monkeypatch, ["still not json"])
    with pytest.raises(ParserError):
        parse_idea("some idea text here")


def test_parse_idea_or_raw_fallback(monkeypatch):
    _stub(monkeypatch, ["garbage"])
    idea, used_fallback = parse_idea_or_raw("my raw idea text for searching")
    assert used_fallback is True
    assert idea.queries[0].text == "my raw idea text for searching"
    assert idea.features == []


def test_raw_query():
    idea = raw_query("one two three four five six seven eight nine ten eleven twelve")
    assert idea.title == "one two three four five six seven eight nine ten"
    assert idea.queries[0].style == "plain"
