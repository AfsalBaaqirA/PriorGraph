"""Slice storage: fetch via adapters, dedupe, write Parquet, build indexes.

Layout per slice under data/slices/<slice_id>/:
  slice_spec.json   manifest.json
  patents.parquet / papers.parquet        (unified schema, per source_type present)
  index/<stem>.vectors.npy|.bm25.pkl|.doc_ids.npy (stem = patents/papers)
"""
import hashlib
import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.agents.retriever import build_index, load_block, retriever_from_blocks
from src.config import CFG, Cfg
from src.slices.validation import ValidatedSlice

COLUMNS = ["doc_id", "source", "source_type", "title", "abstract", "first_claim",
           "date", "labels", "url", "ext_id", "licence", "index_text"]
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def _lock_for(slice_id: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(slice_id, threading.Lock())


def dedupe_key(record: dict) -> str:
    ext = str(record.get("ext_id") or "").strip().lower()
    if ext.startswith("10."):
        return f"doi:{ext}"
    doc_id = str(record.get("doc_id") or "").strip()
    if doc_id:
        return f"doc:{doc_id}"
    title = re.sub(r"\s+", " ", str(record.get("title") or "").lower().strip())
    return f"title:{title}"


def dedupe_records(records: list[dict], existing_keys: set[str] | None = None) -> list[dict]:
    seen = set(existing_keys or ())
    out = []
    for r in records:
        key = dedupe_key(r)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def core_hash(validated: ValidatedSlice) -> str:
    payload = json.dumps(validated.core_dict(), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()[:12]


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "slice").lower()).strip("-")[:24].strip("-")
    return s or "slice"


@dataclass
class SliceBundle:
    slice_id: str
    root: Path
    spec: dict
    status: str = "unknown"
    counts: dict | None = None
    manifest: dict | None = None

    @property
    def patents_parquet(self) -> Path:
        return self.root / "patents.parquet"

    @property
    def papers_parquet(self) -> Path:
        return self.root / "papers.parquet"

    @property
    def index_dir(self) -> Path:
        return self.root / "index"

    def parquet_for(self, source_type: str) -> Path:
        return self.patents_parquet if source_type == "patent" else self.papers_parquet

    @property
    def ready(self) -> bool:
        return self.status == "complete"


class SliceStore:
    def __init__(self, cfg: Cfg = CFG, root: Path | None = None):
        self.cfg = cfg
        self.root = Path(root) if root else cfg.slices_dir

    def slice_id_for(self, validated: ValidatedSlice) -> str:
        return f"{_slug(validated.spec.slice_name)}-{core_hash(validated)}"

    def bundle_dir(self, slice_id: str) -> Path:
        return self.root / slice_id

    def _manifest_path(self, slice_id: str) -> Path:
        return self.bundle_dir(slice_id) / "manifest.json"

    def load_bundle(self, slice_id: str) -> SliceBundle | None:
        path = self._manifest_path(slice_id)
        if not path.exists():
            return None
        m = json.loads(path.read_text(encoding="utf-8"))
        return SliceBundle(slice_id=slice_id, root=self.bundle_dir(slice_id),
                           spec=m.get("spec", {}), status=m.get("status", "unknown"),
                           counts=m.get("counts"), manifest=m)

    def list_bundles(self) -> list[SliceBundle]:
        out = []
        if not self.root.exists():
            return out
        for child in sorted(self.root.iterdir()):
            if child.is_dir():
                b = self.load_bundle(child.name)
                if b:
                    out.append(b)
        return out

    @staticmethod
    def _tokens(phrases) -> set[str]:
        toks: set[str] = set()
        for p in phrases or []:
            toks.update(re.findall(r"[a-z0-9]+", str(p).lower()))
        return toks

    @staticmethod
    def _jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    @staticmethod
    def _cpc_similarity(a: set, b: set) -> float:
        """Prefix-aware CPC overlap: G06T matches G06T7 hierarchically."""
        if not a or not b:
            return 1.0 if not a and not b else 0.0
        used: set[str] = set()
        matches = 0
        for x in a:
            for y in b:
                if y not in used and (x.startswith(y) or y.startswith(x)):
                    matches += 1
                    used.add(y)
                    break
        return matches / max(len(a), len(b))

    def find_match(self, validated: ValidatedSlice) -> SliceBundle | None:
        """Exact core-hash match, else best similarity match over complete slices."""
        target_hash = core_hash(validated)
        bundles = [b for b in self.list_bundles() if b.manifest]
        for b in bundles:
            if b.manifest.get("core_hash") == target_hash and b.status == "complete":
                return b
        best: tuple[float, SliceBundle] | None = None
        core = validated.core_dict()
        kw_toks = self._tokens(core["keywords"])
        for b in bundles:
            if b.status != "complete":
                continue
            other = b.manifest.get("core", {})
            cpc_j = self._cpc_similarity(set(core["cpc_prefixes"]), set(other.get("cpc_prefixes", [])))
            kw_j = self._jaccard(kw_toks, self._tokens(other.get("keywords", [])))
            cat_j = self._jaccard(set(core["arxiv_categories"]), set(other.get("arxiv_categories", [])))
            score = 0.45 * cpc_j + 0.35 * kw_j + 0.20 * cat_j
            if score >= 0.6 and (cpc_j > 0 or kw_j >= 0.5):
                if best is None or score > best[0]:
                    best = (score, b)
        return best[1] if best else None

    def _write_manifest(self, bundle: SliceBundle, updates: dict) -> dict:
        bundle.root.mkdir(parents=True, exist_ok=True)
        m = dict(bundle.manifest or {})
        m.update(updates)
        m["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = bundle.root / "manifest.tmp.json"
        tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
        tmp.replace(bundle.root / "manifest.json")
        bundle.manifest = m
        bundle.status = m.get("status", bundle.status)
        bundle.counts = m.get("counts", bundle.counts)
        return m

    def ensure_slice(self, validated: ValidatedSlice, adapters: dict | None = None,
                     embedder=None, build_indexes: bool = True) -> SliceBundle:
        """Fetch (via adapters), dedupe, persist, and index a slice. Idempotent."""
        from src.sources import get_adapter

        slice_id = self.slice_id_for(validated)
        with _lock_for(slice_id):
            existing = self.load_bundle(slice_id)
            if existing and existing.status == "complete":
                return existing
            bundle = existing or SliceBundle(
                slice_id=slice_id, root=self.bundle_dir(slice_id),
                spec=validated.spec.model_dump(), status="building")
            bundle.root.mkdir(parents=True, exist_ok=True)
            adapters = adapters or {}
            try:
                counts: dict[str, int] = {}
                adapter_stats: dict[str, dict] = {}
                for source_name in validated.spec.sources:
                    adapter = adapters.get(source_name)
                    if adapter is None:
                        try:
                            adapter = get_adapter(source_name, self.cfg)
                        except Exception:
                            continue  # unimplemented/future source: skip, others still build
                    records = adapter.fetch(validated)
                    adapter_stats[source_name] = dict(getattr(adapter, "stats", {}) or {})
                    st = adapter.source_type
                    parquet = bundle.parquet_for(st)
                    existing_rows: list[dict] = []
                    existing_keys: set[str] = set()
                    if parquet.exists():
                        existing_rows = pd.read_parquet(parquet).to_dict("records")
                        existing_keys = {dedupe_key(r) for r in existing_rows}
                    fresh = dedupe_records(records, existing_keys)
                    merged = existing_rows + fresh
                    if merged:
                        df = pd.DataFrame(merged, columns=COLUMNS).drop_duplicates("doc_id", keep="first")
                        tmp = parquet.with_suffix(".tmp.parquet")
                        df.to_parquet(tmp, index=False)
                        tmp.replace(parquet)
                        counts[st] = int(len(df))
                    else:
                        counts[st] = 0
                if build_indexes:
                    for st, stem in (("patent", "patents"), ("paper", "papers")):
                        parquet = bundle.parquet_for(st)
                        if parquet.exists() and counts.get(st, 0) > 0:
                            build_index(parquet, st, self.cfg, embedder=embedder,
                                        index_dir=bundle.index_dir, stem=stem)
                self._write_manifest(bundle, {
                    "slice_id": slice_id,
                    "core_hash": core_hash(validated),
                    "core": validated.core_dict(),
                    "spec": validated.spec.model_dump(),
                    "patent_year_range": list(validated.patent_year_range) if validated.patent_year_range else None,
                    "patent_candidate_count": validated.patent_candidate_count,
                    "warnings": list(validated.warnings),
                    "counts": counts,
                    "adapter_stats": adapter_stats,
                    "status": "complete",
                    "created_at": (bundle.manifest or {}).get("created_at") or datetime.now(timezone.utc).isoformat(),
                })
                (bundle.root / "slice_spec.json").write_text(
                    json.dumps(validated.spec.model_dump(), indent=2), encoding="utf-8")
                return bundle
            except Exception as exc:
                self._write_manifest(bundle, {"status": "failed",
                                              "error_type": type(exc).__name__})
                raise

    def load_retriever(self, bundle: SliceBundle, embedder=None):
        """A Retriever over this slice's blocks (shared embedder supported)."""
        blocks = {}
        for st, stem in (("patent", "patents"), ("paper", "papers")):
            parquet = bundle.parquet_for(st)
            vectors_path = bundle.index_dir / f"{stem}.vectors.npy"
            if parquet.exists() and vectors_path.exists():
                blocks[st] = load_block(self.cfg, st, parquet, bundle.index_dir, stem)
        return retriever_from_blocks(blocks, self.cfg, embedder=embedder)
