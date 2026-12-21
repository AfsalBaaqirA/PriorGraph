"""Deterministic validation of LLM-proposed slice specs.

The LLM proposes; code disposes: budgets are clamped to config caps, arXiv
categories are filtered to an allowlist, HUPD coverage is intersected with
what the metadata feather actually contains (preferring already-cached year
tarballs so a first slice never downloads more than one new tarball).
"""
from dataclasses import dataclass
from pathlib import Path

from src.config import CFG, Cfg
from src.data.hub import bucket_raw_years
from src.data.hupd import cached_year_tars, count_candidates
from src.schemas import SliceSpec

ALLOWED_ARXIV_CATEGORIES = frozenset({
    "astro-ph.EP", "astro-ph.HE", "astro-ph.IM", "astro-ph.SR",
    "cond-mat.mes-hall", "cond-mat.mtrl-sci", "cond-mat.other", "cond-mat.soft",
    "cs.AI", "cs.CL", "cs.CV", "cs.LG", "cs.NE", "cs.RO", "cs.SI", "cs.SY",
    "econ.EM", "eess.AS", "eess.EE", "eess.IV", "eess.SP", "eess.SY",
    "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th",
    "math.CO", "math.OC", "math.ST",
    "nlin.CD", "nucl-ex", "nucl-th",
    "physics.app-ph", "physics.chem-ph", "physics.comp-ph", "physics.data-an",
    "physics.ins-det", "physics.med-ph", "physics.optics",
    "q-bio.BM", "q-bio.NC", "q-bio.QM", "quant-ph",
    "stat.AP", "stat.ML", "stat.TH",
})

HUPD_YEAR_MIN, HUPD_YEAR_MAX = 2004, 2018
_count_cache: dict = {}


@dataclass(frozen=True)
class ValidatedSlice:
    spec: SliceSpec
    patent_year_range: tuple[int, int] | None
    patent_candidate_count: int | None
    warnings: tuple[str, ...] = ()

    def core_dict(self) -> dict:
        """Identity of the slice for exact matching (budgets/name excluded)."""
        s = self.spec
        return {
            "keywords": sorted(k.lower() for k in s.keywords),
            "cpc_prefixes": sorted(s.cpc_prefixes),
            "arxiv_categories": sorted(s.arxiv_categories),
            "year_min": s.year_min,
            "year_max": s.year_max,
            "countries": sorted(s.countries),
        }


def _candidate_count(spec: SliceSpec, years: tuple[int, int], feather: Path | None,
                     cfg: Cfg) -> int | None:
    feather_path = Path(feather) if feather else cfg.meta_feather
    key = (str(feather_path), feather_path.stat().st_mtime_ns if feather_path.exists() else 0,
           tuple(sorted(spec.cpc_prefixes)), years, tuple(k.lower() for k in spec.keywords))
    if key in _count_cache:
        return _count_cache[key]
    n = count_candidates(list(spec.cpc_prefixes), years, list(spec.keywords), feather=feather_path)
    _count_cache[key] = n
    return n


def validate_slice_spec(raw: SliceSpec, cfg: Cfg = CFG, feather: Path | None = None) -> ValidatedSlice:
    warnings: list[str] = []

    categories = [c for c in raw.arxiv_categories if c in ALLOWED_ARXIV_CATEGORIES]
    dropped = [c for c in raw.arxiv_categories if c not in ALLOWED_ARXIV_CATEGORIES]
    if dropped:
        warnings.append(f"dropped unknown arXiv categories: {', '.join(dropped)}")

    max_patents = min(raw.max_patents, cfg.slice_max_patents)
    max_papers = min(raw.max_papers, cfg.slice_max_papers)
    if max_patents < raw.max_patents or max_papers < raw.max_papers:
        warnings.append("budgets clamped to config caps")

    spec = raw.model_copy(update={
        "arxiv_categories": categories,
        "max_patents": max_patents,
        "max_papers": max_papers,
    })

    patent_years: tuple[int, int] | None = None
    candidate_count: int | None = None
    if "US" not in spec.countries:
        warnings.append("HUPD covers US filings only; patent fetch skipped for this slice")
    else:
        lo, hi = max(spec.year_min, HUPD_YEAR_MIN), min(spec.year_max, HUPD_YEAR_MAX)
        if lo > hi:
            warnings.append(f"no HUPD overlap for years {spec.year_min}-{spec.year_max}")
        else:
            available = sorted(
                {y for y in cached_year_tars() if lo <= y <= hi}
                | {y for y in bucket_raw_years() if lo <= y <= hi})
            if available:
                patent_years = (available[0], available[-1]) if len(available) > 1 else (available[0], available[0])
                if len(available) == 1 and available[0] != lo or len(available) == 1 and available[0] != hi:
                    warnings.append(f"patent years limited to available HUPD tarball(s): {available}")
            else:
                patent_years = (hi, hi)
                warnings.append(f"patent years limited to latest HUPD year in range: {hi} (one tarball)")
            candidate_count = _candidate_count(spec, patent_years, feather, cfg)
            if candidate_count == 0:
                warnings.append("HUPD metadata count is zero for this slice in the effective years")

    return ValidatedSlice(spec=spec, patent_year_range=patent_years,
                          patent_candidate_count=candidate_count,
                          warnings=tuple(warnings))
