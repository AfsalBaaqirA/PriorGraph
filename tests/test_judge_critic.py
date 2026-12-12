"""Judge stub tests + full critic verify rules (architecture.md §11)."""
import json

import pytest

from src.agents import critic as critic_mod
from src.agents import judge as judge_mod
from src.agents.critic import compute_metrics, verify
from src.agents.judge import judge, JudgeError
from src.schemas import Candidate, Feature, Idea, OverlapJudgement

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


def _judgement(pairs, doc_id="hupd:123"):
    return OverlapJudgement(doc_id=doc_id, judgements=[
        {"feature_id": fid, "label": label, "quote": q, "field": f}
        for fid, label, q, f in pairs
    ])


def test_critic_exact_and_downgrades():
    j = _judgement([
        ("f1", "covered", "measures sweat conductivity using electrodes", "abstract"),
        ("f2", "partial", "completely invented wording that is absent", "abstract"),
        ("f3", "not_covered", None, None),
    ])
    res = verify(IDEA, CAND, j)
    by_id = {c.feature_id: c for c in res.checks}
    assert by_id["f1"].final_label == "covered" and by_id["f1"].status == "ok"
    assert by_id["f2"].final_label == "not_supported" and by_id["f2"].status == "failed"
    assert by_id["f3"].final_label == "not_covered"


def test_critic_wrong_field_and_missing_and_unknown():
    j = _judgement([
        ("f1", "covered", "measures sweat conductivity using electrodes", "title"),  # in abstract
        ("f9", "covered", "measures sweat conductivity using electrodes", "abstract"),  # unknown
    ])
    res = verify(IDEA, CAND, j)
    by_id = {c.feature_id: c for c in res.checks}
    assert [c.feature_id for c in res.checks] == ["f1", "f2", "f3"]  # unknown dropped
    assert by_id["f1"].status == "ok" and by_id["f1"].wrong_field is True
    assert by_id["f2"].final_label == "not_covered"  # missing feature
    assert by_id["f3"].final_label == "not_covered"


def test_critic_too_short_and_ellipsis():
    j = _judgement([
        ("f1", "covered", "sweat conductivity", "abstract"),  # < 20 normalised chars
        ("f2", "covered", "and estimates hydration ... from the measurement", "abstract"),
        ("f3", "covered", "from the measurement ... estimates hydration", "abstract"),  # wrong order
    ])
    res = verify(IDEA, CAND, j)
    finals = {c.feature_id: c.final_label for c in res.checks}
    assert finals == {"f1": "not_supported", "f2": "covered", "f3": "not_supported"}


def test_critic_wrong_doc_id_drops_all():
    j = _judgement([("f1", "covered", "measures sweat conductivity using electrodes", "abstract")],
                   doc_id="hupd:999")
    res = verify(IDEA, CAND, j)
    assert all(c.final_label == "not_covered" for c in res.checks)


def test_critic_second_pass_rescue(monkeypatch):
    monkeypatch.setattr(critic_mod, "second_pass_supports", lambda f, label, span: True)
    j = _judgement([
        ("f1", "covered", "measures sweat conductivity using electrode arrays", "abstract"),
        ("f2", "not_covered", None, None),
        ("f3", "not_covered", None, None),
    ])
    res = verify(IDEA, CAND, j, use_llm_second_pass=True, fuzzy_borderline=50)
    c = res.checks[0]
    assert c.status == "rescued_by_llm" and c.final_label == "covered"
    # displayed quote is the REAL span, verbatim in the source
    assert "sweat conductivity using electrodes" in c.quote


def test_critic_second_pass_declines(monkeypatch):
    monkeypatch.setattr(critic_mod, "second_pass_supports", lambda f, label, span: False)
    j = _judgement([
        ("f1", "covered", "measures sweat conductivity using electrode arrays", "abstract"),
        ("f2", "not_covered", None, None),
        ("f3", "not_covered", None, None),
    ])
    res = verify(IDEA, CAND, j, use_llm_second_pass=True, fuzzy_borderline=50)
    assert res.checks[0].final_label == "not_supported"


def test_metrics_before_after():
    j = _judgement([
        ("f1", "covered", "measures sweat conductivity using electrodes", "abstract"),
        ("f2", "partial", "completely invented wording that is absent", "abstract"),
        ("f3", "not_covered", None, None),
    ])
    res = verify(IDEA, CAND, j)
    m = compute_metrics([(CAND, res)])
    assert m["quotes_total"] == 2 and m["quotes_failed_raw"] == 1
    assert m["quote_fail_rate_before"] == 0.5
    assert m["quote_fail_rate_after"] == 0.0 and m["labels_downgraded_not_supported"] == 1


def test_judge_valid_and_repair(monkeypatch):
    good = json.dumps({"doc_id": "hupd:123", "judgements": [
        {"feature_id": "f1", "label": "covered",
         "quote": "measures sweat conductivity using electrodes", "field": "abstract"},
        {"feature_id": "f2", "label": "partial",
         "quote": "estimates hydration from the measurement", "field": "abstract"},
        {"feature_id": "f3", "label": "not_covered", "quote": None, "field": None},
    ]})
    responses = iter(["not json", good])
    monkeypatch.setattr(judge_mod, "llm_text",
                        lambda *a, **k: (next(responses), "stub"))
    out = judge(IDEA, CAND)
    assert out.judgements[0].label == "covered"


def test_judge_fails_twice(monkeypatch):
    monkeypatch.setattr(judge_mod, "llm_text", lambda *a, **k: ("garbage", "stub"))
    with pytest.raises(JudgeError):
        judge(IDEA, CAND)
