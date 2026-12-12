"""Hand-computed Reciprocal Rank Fusion expectations (architecture.md §7.4)."""
import pytest

from src.agents.retriever import rrf, tokenize


def test_rrf_hand_computed():
    # a: 1/(60+1) + 1/(60+2); b: 1/(60+2) + 1/(60+1); c: 1/(60+3); d: 1/(60+3)
    out = rrf([["a", "b", "c"], ["b", "a", "d"]], k=60, top=4)
    assert [doc for doc, _ in out[:2]] == ["a", "b"]  # tie -> first-seen order
    assert out[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert out[1][1] == pytest.approx(1 / 61 + 1 / 62)
    assert [doc for doc, _ in out[2:]] == ["c", "d"]
    assert out[2][1] == pytest.approx(1 / 63)


def test_rrf_top_truncates():
    assert [d for d, _ in rrf([["x", "y", "z"]], top=2)] == ["x", "y"]


def test_tokenize_bm25():
    assert tokenize("A System, comprising Sensors!") == ["system", "comprising", "sensors"]
