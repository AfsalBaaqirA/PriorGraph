"""Rerank ordering logic with a stub scorer (no model download in tests)."""
import pytest

from src.agents.retriever import filter_by_rerank_score, sort_by_rerank
from src.schemas import Candidate


def _cand(doc_id: str, score=None) -> Candidate:
    return Candidate(doc_id=doc_id, source="hupd", source_type="patent",
                     title=f"Title {doc_id}", abstract="abstract", rerank_score=score)


def test_sort_by_rerank_orders_and_truncates():
    cands = [_cand("a"), _cand("b"), _cand("c")]
    out = sort_by_rerank(cands, [0.2, 0.9, 0.5], top=2)
    assert [c.doc_id for c in out] == ["b", "c"]
    assert [c.rerank_score for c in out] == [0.9, 0.5]
    # originals untouched (model_copy, not mutation)
    assert all(c.rerank_score is None for c in cands)


def test_filter_by_rerank_score_gate():
    kept = filter_by_rerank_score(
        [_cand("a", 2.0), _cand("b", -1.0), _cand("c", -1.01), _cand("d", None)], min_score=-1.0)
    assert [c.doc_id for c in kept] == ["a", "b", "d"]  # boundary kept; unscored passes (ablation)


def test_sort_by_rerank_length_mismatch_raises():
    with pytest.raises(ValueError):
        sort_by_rerank([_cand("a")], [0.1, 0.2], top=1)
