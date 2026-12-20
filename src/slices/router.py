"""Slice routing: idea -> validated spec -> existing slice or background build."""
import threading
from dataclasses import dataclass, field

from src.agents.slice_generator import generate_slice_or_fallback
from src.config import CFG, Cfg
from src.schemas import Idea, SliceSpec
from src.slices.store import SliceBundle, SliceStore
from src.slices.validation import ValidatedSlice, validate_slice_spec


@dataclass
class RouteResult:
    status: str  # "ready" | "building" | "fallback"
    validated: ValidatedSlice
    bundle: SliceBundle | None = None
    slice_fallback: bool = False
    warnings: tuple[str, ...] = field(default_factory=tuple)

    @property
    def slice_id(self) -> str | None:
        return self.bundle.slice_id if self.bundle else None

    def as_dict(self) -> dict:
        return {
            "slice_id": self.slice_id,
            "status": self.status,
            "spec": self.validated.spec.model_dump(),
            "patent_candidate_count": self.validated.patent_candidate_count,
            "warnings": list(self.validated.warnings),
            "slice_fallback": self.slice_fallback,
            "counts": self.bundle.counts if self.bundle else None,
        }


class SliceRouter:
    def __init__(self, cfg: Cfg = CFG, store: SliceStore | None = None):
        self.cfg = cfg
        self.store = store or SliceStore(cfg)
        self._building: set[str] = set()
        self._lock = threading.Lock()

    def _start_build(self, validated: ValidatedSlice) -> str:
        slice_id = self.store.slice_id_for(validated)
        with self._lock:
            if slice_id in self._building:
                return slice_id
            self._building.add(slice_id)

        def _run():
            try:
                self.store.ensure_slice(validated)
            except Exception:
                pass  # manifest records the failure; next request may retry
            finally:
                with self._lock:
                    self._building.discard(slice_id)

        threading.Thread(target=_run, daemon=True).start()
        return slice_id

    def resolve(self, idea_text: str, idea: Idea | None = None, *,
                use_expansion: bool = True, build: bool = False) -> RouteResult:
        if use_expansion:
            spec, used_fb = generate_slice_or_fallback(idea_text, idea)
        else:
            spec = SliceSpec(
                slice_name=self.cfg.slice_name,
                keywords=[" ".join(idea_text.split())[:80]],
                cpc_prefixes=list(self.cfg.cpc_prefixes),
                arxiv_categories=[],
                year_min=self.cfg.year_range[0], year_max=self.cfg.year_range[1],
                countries=["US"],
                max_patents=self.cfg.slice_max_patents,
                max_papers=self.cfg.slice_max_papers,
                sources=["hupd", "arxiv"],
            )
            used_fb = True
        validated = validate_slice_spec(spec, self.cfg)
        match = self.store.find_match(validated)
        if match is not None and match.ready:
            return RouteResult(status="ready", validated=validated, bundle=match,
                               slice_fallback=used_fb)
        if build:
            bundle = self.store.ensure_slice(validated)
            return RouteResult(status="ready", validated=validated, bundle=bundle,
                               slice_fallback=used_fb)
        slice_id = self._start_build(validated)
        predicted = SliceBundle(slice_id=slice_id, root=self.store.bundle_dir(slice_id),
                                spec=validated.spec.model_dump(), status="building")
        return RouteResult(status="building", validated=validated, bundle=predicted,
                           slice_fallback=used_fb)

    def status(self, slice_id: str) -> dict:
        bundle = self.store.load_bundle(slice_id)
        if bundle is None:
            with self._lock:
                building = slice_id in self._building
            return {"slice_id": slice_id, "status": "building" if building else "unknown"}
        return {"slice_id": slice_id, "status": bundle.status, "counts": bundle.counts,
                "spec": bundle.spec,
                "warnings": (bundle.manifest or {}).get("warnings", [])}
