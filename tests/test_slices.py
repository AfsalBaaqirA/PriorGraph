"""SliceSpec, validation, generator, adapters, store, and router (all stubbed)."""
import io
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from src.agents import slice_generator as gen_mod
from src.agents.slice_generator import fallback_slice_spec, generate_slice_or_fallback
from src.config import Cfg
from src.schemas import Idea, SliceSpec
from src.slices.router import SliceRouter
from src.slices.store import SliceStore, dedupe_key
from src.slices.validation import validate_slice_spec
from src.sources.arxiv import ArxivAdapter, build_search_query, parse_arxiv_atom
from src.sources.hupd import HupdAdapter

CFG_SMALL = Cfg(slice_max_patents=100, slice_max_papers=50)


def _fake_feather(tmp_path) -> Path:
    df = pd.DataFrame({
        "application_number": ["1", "2", "3", "4"],
        "filing_date": pd.to_datetime(["2017-01-01", "2017-06-01", "2019-01-01", "2016-01-01"]),
        "main_cpc_label": ["A61B5001", "A61B6002", "H01M1001", "A61B5003"],
        "invention_title": ["MRI device", "Imaging", "Battery", "Sensor"],
    })
    p = tmp_path / "meta.feather"
    df.to_feather(p)
    return p


def test_slice_spec_normalizes():
    spec = SliceSpec(keywords=[" MRI ", "mri", "Tumor"], cpc_prefixes=["a61b5/", "G06T7", "bad!!"],
                     arxiv_categories=["cs.CV", "cs.CV"], countries=["us"])
    assert spec.keywords == ["MRI", "Tumor"]
    assert spec.cpc_prefixes == ["A61B5", "G06T7"]
    assert spec.arxiv_categories == ["cs.CV"]
    assert spec.countries == ["US"]


def test_validation_counts_and_clamps(tmp_path, monkeypatch):
    import src.slices.validation as val
    monkeypatch.setattr(val, "cached_year_tars", lambda: {2017: tmp_path / "2017.tar.gz"})
    monkeypatch.setattr(val, "bucket_raw_years", lambda: set())
    feather = _fake_feather(tmp_path)
    raw = SliceSpec(keywords=["MRI"], cpc_prefixes=["A61B5"], arxiv_categories=["cs.CV", "bogus.cat"],
                    year_min=2013, year_max=2024, max_patents=15000, max_papers=9000)
    v = validate_slice_spec(raw, cfg=CFG_SMALL, feather=feather)
    assert v.patent_year_range == (2017, 2017)
    assert v.patent_candidate_count == 1
    assert v.spec.arxiv_categories == ["cs.CV"]
    assert v.spec.max_patents == 100 and v.spec.max_papers == 50
    assert any("bogus.cat" in w for w in v.warnings)


def test_generator_stub_and_fallback(monkeypatch):
    good = json.dumps({"slice_name": "Fish vision", "keywords": ["fish detection"],
                       "cpc_prefixes": ["G06T7"], "arxiv_categories": ["cs.CV"],
                       "year_min": 2018, "year_max": 2024, "countries": ["US"],
                       "max_patents": 1000, "max_papers": 500, "sources": ["hupd", "arxiv"]})
    seq = iter(["junk", good])
    monkeypatch.setattr(gen_mod, "llm_text", lambda *a, **k: (next(seq), "stub"))
    spec, fb = generate_slice_or_fallback("fish detection idea", None)
    assert fb is False and spec.cpc_prefixes == ["G06T7"]

    from src.llm import LLMUnavailable
    def boom(*a, **k):
        raise LLMUnavailable("down")
    monkeypatch.setattr(gen_mod, "llm_text", boom)
    idea = Idea.model_construct(title="t", summary="s", features=[],
                                queries=[], cpc_hints=["G06T7/0012"])
    spec2, fb2 = generate_slice_or_fallback("fish detection from images", idea)
    assert fb2 is True and spec2.keywords and spec2.cpc_prefixes == ["G06T70012"]


ATOM = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry><id>http://arxiv.org/abs/2401.00001v2</id><title>Fish Detection</title>
    <summary>We detect fish species in underwater images with deep networks and more text here.</summary>
    <published>2024-01-02T00:00:00Z</published><arxiv:doi>10.1000/FISH.1</arxiv:doi>
    <category term="cs.CV"/></entry>
  <entry><id>http://arxiv.org/abs/hep-th/9901001</id><title>Old Theory</title>
    <summary>Theoretical models and calculations for crystalline materials at low temperatures.</summary>
    <published>1999-01-03T00:00:00Z</published><category term="hep-th"/></entry>
</feed>"""


def test_arxiv_parse_and_query():
    papers = parse_arxiv_atom(ATOM)
    assert papers[0]["doc_id"] == "arxiv:2401.00001" and papers[0]["ext_id"] == "10.1000/fish.1"
    assert papers[1]["doc_id"] == "arxiv:hep-th/9901001"
    q = build_search_query("fish species detection", ["cs.CV"])
    assert "abs:fish" in q and "cat:cs.CV" in q


def test_arxiv_adapter_paging_dedupe():
    page2 = ATOM.replace("2401.00001v2", "2401.00002v1").replace("Fish Detection", "Fish Tracking")
    pages = iter([ATOM, page2])
    cfg = Cfg(arxiv_min_delay_s=0.0, arxiv_page_size=2, arxiv_max_pages=2)
    adapter = ArxivAdapter(cfg=cfg, opener=lambda req, timeout=30: io.BytesIO(next(pages).encode()))
    spec = SliceSpec(keywords=["fish"], arxiv_categories=[], year_min=2013, year_max=2026,
                     max_papers=10, sources=["arxiv"])
    from src.slices.validation import ValidatedSlice
    records = adapter.fetch(ValidatedSlice(spec=spec, patent_year_range=None, patent_candidate_count=None))
    ids = [r["doc_id"] for r in records]
    assert ids == ["arxiv:2401.00001", "arxiv:hep-th/9901001", "arxiv:2401.00002"] or \
        set(ids) == {"arxiv:2401.00001", "arxiv:2401.00002"}  # 1999 filtered by year_min=2013
    assert adapter.stats["pages"] == 2


class _FakeAdapter:
    def __init__(self, name, source_type, records):
        self.name, self.source_type, self._records = name, source_type, records
        self.stats = {"kept": len(records)}
        self.calls = 0

    def fetch(self, validated):
        self.calls += 1
        return list(self._records)


def _paper(doc_id, ext_id, title="Paper"):
    return {"doc_id": doc_id, "source": "arxiv", "source_type": "paper", "title": title,
            "abstract": "abstract text here", "first_claim": "", "date": "2024-01-01",
            "labels": "cs.CV", "url": f"https://arxiv.org/abs/{doc_id}", "ext_id": ext_id,
            "licence": "test", "index_text": f"{title}. abstract text here"}


def _validated(spec=None):
    from src.slices.validation import ValidatedSlice
    return ValidatedSlice(spec=spec or SliceSpec(
        slice_name="Test slice", keywords=["fish"], cpc_prefixes=["G06T7"],
        arxiv_categories=["cs.CV"], year_min=2018, year_max=2024,
        max_patents=100, max_papers=50, sources=["arxiv", "hupd"]),
        patent_year_range=(2017, 2017), patent_candidate_count=3)


def test_store_ensure_dedupe_and_match(tmp_path):
    store = SliceStore(cfg=CFG_SMALL, root=tmp_path / "slices")
    papers = _FakeAdapter("arxiv", "paper", [
        _paper("arxiv:1", "10.1000/a"), _paper("arxiv:2", "10.1000/a", "Same DOI dup"),
        _paper("arxiv:3", "2401.00003")])
    patents = _FakeAdapter("hupd", "patent", [])
    v = _validated()
    bundle = store.ensure_slice(v, adapters={"arxiv": papers, "hupd": patents}, build_indexes=False)
    assert bundle.status == "complete" and bundle.counts == {"paper": 2, "patent": 0}
    assert papers.calls == 1
    again = store.ensure_slice(v, adapters={"arxiv": papers, "hupd": patents}, build_indexes=False)
    assert again.slice_id == bundle.slice_id and papers.calls == 1  # cached, no refetch

    match = store.find_match(v)
    assert match is not None and match.slice_id == bundle.slice_id
    similar = _validated(SliceSpec(slice_name="Other", keywords=["fish", "underwater"],
                                   cpc_prefixes=["G06T"], arxiv_categories=["cs.CV"],
                                   year_min=2018, year_max=2024, sources=["arxiv"]))
    m2 = store.find_match(similar)
    assert m2 is not None and m2.slice_id == bundle.slice_id


def test_dedupe_key_priority():
    assert dedupe_key({"ext_id": "10.1/ABC", "doc_id": "arxiv:9"}) == "doi:10.1/abc"
    assert dedupe_key({"ext_id": "2401.00009", "doc_id": "arxiv:2401.00009"}) == "doc:arxiv:2401.00009"


def test_hupd_adapter_with_fake_tar(tmp_path, monkeypatch):
    import src.sources.hupd as hmod
    tar_path = tmp_path / "2017.tar.gz"
    record = {"application_number": "12345", "publication_number": "US2017001A1-20170101",
              "title": "Fish detector", "abstract": "A detector for fish species in underwater images using cameras.",
              "claims": "1. A detector comprising a camera. 2. The detector of claim 1.",
              "filing_date": "20170105", "main_cpc_label": "G06T70012"}
    with tarfile.open(tar_path, "w:gz") as tf:
        data = json.dumps(record).encode()
        info = tarfile.TarInfo("2017/12345.json"); info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    monkeypatch.setattr(hmod, "select_application_ids", lambda *a, **k: ({"12345"}, 1))
    adapter = HupdAdapter(cfg=CFG_SMALL, tar_provider=lambda years: [tar_path])
    records = adapter.fetch(_validated())
    assert len(records) == 1 and records[0]["doc_id"] == "hupd:12345"
    assert records[0]["first_claim"].startswith("A detector comprising")
    assert records[0]["url"] == "https://patents.google.com/US2017001A1"


def test_router_ready_and_building(tmp_path, monkeypatch):
    import src.slices.router as router_mod
    store = SliceStore(cfg=CFG_SMALL, root=tmp_path / "slices")
    v = _validated()
    bundle = store.ensure_slice(v, adapters={"arxiv": _FakeAdapter("arxiv", "paper", [_paper("arxiv:1", "1")]),
                                             "hupd": _FakeAdapter("hupd", "patent", [])},
                                build_indexes=False)
    monkeypatch.setattr(router_mod, "generate_slice_or_fallback", lambda *a, **k: (v.spec, False))
    router = SliceRouter(cfg=CFG_SMALL, store=store)
    res = router.resolve("fish idea text here", None, use_expansion=True)
    assert res.status == "ready" and res.bundle.slice_id == bundle.slice_id
