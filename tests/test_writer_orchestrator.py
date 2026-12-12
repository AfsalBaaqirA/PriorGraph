"""Writer division-of-labour + orchestrator pipeline with stubs (no live LLM)."""
import json

import pytest

from src.agents import writer as writer_mod
from src.agents.critic import verify
from src.agents.judge import JudgeError
from src import orchestrator as orch_mod
from src.schemas import Candidate, CriticResult, Feature, Idea, QuoteCheck, OverlapJudgement

IDEA = Idea(
    title="Sweat patch",
    summary="A patch estimates hydration from sweat conductivity.",
    features=[
        Feature(id="f1", text="sweat conductivity sensing"),
        Feature(id="f2", text="hydration estimation"),
        Feature(id="f3", text="haptic drink alert"),
    ],
    queries=[{"text": "sweat conductivity patch", "style": "plain"}] * 6,
)
CAND = Candidate(
    doc_id="hupd:123", source="hupd", source_type="patent",
    title="Sweat Sensor Patch",
    abstract="A wearable patch measures sweat conductivity using electrodes "
             "and estimates hydration from the measurement.",
    first_claim="A system comprising a patch configured to buzz when hydration is low.",
)
RESULT = CriticResult(doc_id="hupd:123", checks=[
    QuoteCheck(feature_id="f1", original_label="covered", final_label="covered",
               quote="measures sweat conductivity using electrodes", status="ok"),
    QuoteCheck(feature_id="f2", original_label="partial", final_label="not_supported",
               quote="invented phrase here", status="failed"),
    QuoteCheck(feature_id="f3", original_label="not_covered", final_label="not_covered",
               quote=None, status="no_quote_needed"),
])
PAIRS = [(CAND, RESULT)]


def test_writer_code_built_rows_and_citation_strip(monkeypatch):
    payload = json.dumps({
        "related_work_markdown": "Build on [hupd:123] electrodes.\nIgnore [hupd:999] fake.",
        "open_space_markdown": "f2 remains open.",
        "cited_doc_ids": ["hupd:123", "hupd:999"],
    })
    monkeypatch.setattr(writer_mod, "llm_text", lambda *a, **k: (payload, "stub-strong"))
    report = writer_mod.write_report(IDEA, PAIRS)
    assert len(report.possibly_patented_or_published) == 1  # only verified f1 row kept
    assert report.possibly_patented_or_published[0].feature_id == "f1"
    assert report.open_space == ["f2", "f3"]  # f2 downgraded -> counts as no coverage
    assert "hupd:999" not in report.related_work_markdown
    assert report.cited_doc_ids == ["hupd:123"]
    assert "not legal advice" in report.disclaimer


def test_writer_template_fallback(monkeypatch):
    from src.llm import LLMUnavailable
    def boom(*a, **k):
        raise LLMUnavailable("no chain")
    monkeypatch.setattr(writer_mod, "llm_text", boom)
    report = writer_mod.write_report(IDEA, PAIRS)
    assert "Sweat Sensor Patch" in report.related_work_markdown
    assert "f2" in report.open_space_markdown
    assert report.possibly_patented_or_published[0].quote.startswith("measures sweat")


class _FakeRetriever:
    def search(self, idea, live=False):
        return {"patent": [CAND], "paper": []}


def test_orchestrator_end_to_end(tmp_path, monkeypatch):
    from src.db import connect_db as real_connect
    monkeypatch.setattr(orch_mod, "parse_idea_or_raw", lambda t: (IDEA, False))
    monkeypatch.setattr(orch_mod, "_get_retriever", lambda: _FakeRetriever())
    monkeypatch.setattr(orch_mod, "judge", lambda idea, cand: OverlapJudgement(
        doc_id=cand.doc_id, judgements=[
            {"feature_id": "f1", "label": "covered",
             "quote": "measures sweat conductivity using electrodes", "field": "abstract"},
            {"feature_id": "f2", "label": "not_covered", "quote": None, "field": None},
            {"feature_id": "f3", "label": "not_covered", "quote": None, "field": None},
        ]))
    monkeypatch.setattr(orch_mod, "connect_db", lambda: real_connect(tmp_path / "t.db"))

    from src.llm import LLMUnavailable
    monkeypatch.setattr(writer_mod, "llm_text",
                        lambda *a, **k: (_ for _ in ()).throw(LLMUnavailable("x")))
    out = orch_mod.run_detailed("some idea text", retriever=_FakeRetriever())
    assert len(out.report.possibly_patented_or_published) == 1
    assert out.run_token and out.metrics["n_judged"] == 1 and out.metrics["skipped_judge"] == 0


def test_orchestrator_skips_failed_judge(tmp_path, monkeypatch):
    from src.db import connect_db as real_connect
    monkeypatch.setattr(orch_mod, "parse_idea_or_raw", lambda t: (IDEA, False))
    def boom(idea, cand):
        raise JudgeError("invalid twice")
    monkeypatch.setattr(orch_mod, "judge", boom)
    monkeypatch.setattr(orch_mod, "connect_db", lambda: real_connect(tmp_path / "t.db"))
    from src.llm import LLMUnavailable
    monkeypatch.setattr(writer_mod, "llm_text",
                        lambda *a, **k: (_ for _ in ()).throw(LLMUnavailable("x")))
    out = orch_mod.run_detailed("some idea text", retriever=_FakeRetriever())
    assert out.skipped_judge == 1 and out.report.possibly_patented_or_published == []
