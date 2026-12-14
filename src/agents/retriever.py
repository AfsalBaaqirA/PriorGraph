"""Hybrid retriever: BM25 + dense (FAISS) -> RRF fusion (architecture.md §7).

The global block is the HUPD patent corpus. Idea-driven slices (src/slices/)
reuse the same block machinery with per-slice Parquet/index directories via
``retriever_from_blocks``.

CLI (from project root):
    python -m src.agents.retriever build            # build the global patent index
    python -m src.agents.retriever search "<query>" # hybrid top-10 smoke test
"""
import argparse
import hashlib
import json
import os
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG, Cfg          # noqa: E402
from src.schemas import Candidate, Idea  # noqa: E402

# Global source_type -> (file stem, parquet path). Paper blocks now come from
# idea-driven slices (src/slices/), loaded via retriever_from_blocks.
SOURCES: dict[str, tuple[str, Path]] = {
    "patent": ("patents", CFG.patents_parquet),
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in",
    "is", "it", "its", "of", "on", "or", "that", "the", "to", "with",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in STOPWORDS]


def rrf(rankings: list[list[str]], k: int = 60, top: int = 30) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: RRF(d) = sum_r 1/(k + rank_r(d)), ranks start at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top]


def sort_by_rerank(candidates: list[Candidate], scores, top: int) -> list[Candidate]:
    """Order candidates by rerank score (desc), set rerank_score, truncate to top."""
    scores = [float(s) for s in scores]
    if len(scores) != len(candidates):
        raise ValueError(f"score/candidate length mismatch: {len(scores)} vs {len(candidates)}")
    paired = sorted(zip(candidates, scores), key=lambda cs: cs[1], reverse=True)[:top]
    return [c.model_copy(update={"rerank_score": s}) for c, s in paired]


def filter_by_rerank_score(candidates: list[Candidate],
                           min_score: float) -> list[Candidate]:
    """Relevance gate: drop candidates whose rerank score is below min_score.

    Candidates with no rerank score (reranker disabled / ablation) pass through.
    Product paths (search/API/timeline) apply this so off-corpus ideas return
    fewer-or-zero results instead of forced unrelated top-15s. Evaluation uses
    fuse()/rerank() rankings directly, ungated.
    """
    return [c for c in candidates
            if c.rerank_score is None or c.rerank_score >= min_score]


def _candidate_text(c: Candidate) -> str:
    """Rebuild the indexed text (title. abstract first_claim) from Candidate fields."""
    return " ".join(p for p in (f"{c.title}.", c.abstract, c.first_claim) if p.strip())


def load_embedder(cfg: Cfg = CFG) -> SentenceTransformer:
    model = SentenceTransformer(cfg.embed_model, device="cpu")
    model.max_seq_length = cfg.max_seq_length
    return model


def _index_paths(cfg: Cfg, stem: str, index_dir: Path | None = None) -> dict[str, Path]:
    base = Path(index_dir) if index_dir else cfg.index_dir
    return {
        "faiss": base / f"{stem}.faiss",
        "bm25": base / f"{stem}.bm25.pkl",
        "doc_ids": base / f"{stem}.doc_ids.npy",
    }


def build_index(parquet: Path, source_type: str, cfg: Cfg = CFG,
                embedder: SentenceTransformer | None = None,
                index_dir: Path | None = None, stem: str | None = None) -> dict:
    """Build one BM25+FAISS pair. Returns its manifest entry.

    Defaults preserve the global layout; slices pass ``index_dir``/``stem``.
    """
    stem = stem or SOURCES[source_type][0]
    index_dir = Path(index_dir) if index_dir else cfg.index_dir
    df = pd.read_parquet(parquet)
    texts = df["index_text"].astype(str).tolist()
    doc_ids = df["doc_id"].astype(str).tolist()

    bm25 = BM25Okapi([tokenize(t) for t in texts])

    model = embedder or load_embedder(cfg)
    vectors = model.encode(
        texts, batch_size=32, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    ).astype("float32")
    vectors = np.ascontiguousarray(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])  # cosine on unit vectors
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    paths = _index_paths(cfg, stem, index_dir)
    faiss.write_index(index, str(paths["faiss"]))
    with open(paths["bm25"], "wb") as f:
        pickle.dump(bm25, f, protocol=4)
    np.save(paths["doc_ids"], np.array(doc_ids))

    entry = {
        "source_type": source_type,
        "parquet": str(parquet),
        "rows": int(len(df)),
        "dim": int(vectors.shape[1]),
        "doc_ids_sha256": hashlib.sha256("\n".join(doc_ids).encode()).hexdigest(),
        "files": {k: {"path": str(v), "bytes": int(v.stat().st_size)} for k, v in paths.items()},
    }
    print(f"built {stem}: rows={len(df)} dim={vectors.shape[1]} -> {index_dir}")
    return entry


def build_all(cfg: Cfg = CFG, only: str | None = None) -> Path:
    """Build available source-type indexes (or just `only`); skip missing parquets.

    With ``only``, existing manifest entries for other source types are preserved
    (e.g. building papers does not re-encode patents).
    """
    embedder = load_embedder(cfg)
    entries, skipped = {}, []
    sources = {only: SOURCES[only]} if only else SOURCES
    manifest_path = cfg.index_dir / "manifest.json"
    if only and manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = dict(existing.get("indexes", {}))
            skipped = [s for s in existing.get("skipped", []) if s.get("source_type") != only]
        except Exception:
            entries, skipped = {}, []
    for source_type, (_stem, parquet) in sources.items():
        if parquet.exists():
            entries[source_type] = build_index(parquet, source_type, cfg, embedder)
        else:
            skipped.append({"source_type": source_type, "parquet": str(parquet),
                            "reason": "parquet not found (future corpus); index skipped"})
            print(f"skip {source_type}: {parquet} not found (ready when it exists)")
    manifest = {
        "corpus_version": cfg.corpus_version,
        "slice_name": cfg.slice_name,
        "cpc_prefixes": list(cfg.cpc_prefixes),
        "year_range": list(cfg.year_range),
        "max_patents": cfg.max_patents,
        "slice_max_papers": cfg.slice_max_papers,
        "embed_model": cfg.embed_model,
        "max_seq_length": cfg.max_seq_length,
        "faiss_index": cfg.faiss_index,
        "bm25_backend": cfg.bm25_backend,
        "k_rrf": cfg.k_rrf,
        "n_per_list": cfg.n_per_list,
        "n_fused_per_type": cfg.n_fused_per_type,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "indexes": entries,
        "skipped": skipped,
    }
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.index_dir / "manifest.json"
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(f"wrote manifest: {out}")
    return out


class _Block:
    """One loaded index pair + its rows."""

    def __init__(self, cfg: Cfg, source_type: str, parquet: Path | None = None,
                 index_dir: Path | None = None, stem: str | None = None):
        default_stem, default_parquet = SOURCES[source_type]
        stem = stem or default_stem
        parquet = Path(parquet) if parquet else default_parquet
        paths = _index_paths(cfg, stem, index_dir)
        self.df = pd.read_parquet(parquet)
        self.rows = {str(r["doc_id"]): r for _, r in self.df.iterrows()}
        self.doc_ids = [str(x) for x in np.load(paths["doc_ids"], allow_pickle=False).tolist()]
        with open(paths["bm25"], "rb") as f:
            self.bm25 = pickle.load(f)
        self.faiss = faiss.read_index(str(paths["faiss"]))
        if not (len(self.doc_ids) == self.faiss.ntotal == len(self.df)):
            raise RuntimeError(
                f"{stem} index misaligned (doc_ids={len(self.doc_ids)}, "
                f"faiss={self.faiss.ntotal}, parquet={len(self.df)}); rebuild indexes")


def retriever_from_blocks(blocks: dict[str, _Block], cfg: Cfg = CFG,
                          embedder: SentenceTransformer | None = None) -> "Retriever":
    """Build a Retriever over pre-loaded blocks (used for idea-driven slices)."""
    obj = object.__new__(Retriever)
    obj.cfg = cfg
    obj.model = embedder or load_embedder(cfg)
    obj._reranker = None
    obj.blocks = blocks
    return obj


def load_block(cfg: Cfg, source_type: str, parquet: Path, index_dir: Path,
               stem: str) -> _Block:
    return _Block(cfg, source_type, parquet=parquet, index_dir=index_dir, stem=stem)


class Retriever:
    """Loads available index pairs once; hybrid BM25+dense search with RRF fusion."""

    def __init__(self, cfg: Cfg = CFG):
        self.cfg = cfg
        self.model = load_embedder(cfg)
        self._reranker: CrossEncoder | None = None  # loaded lazily on first rerank()
        self.blocks: dict[str, _Block] = {}
        for source_type, (stem, parquet) in SOURCES.items():
            paths = _index_paths(cfg, stem)
            if parquet.exists() and all(p.exists() for p in paths.values()):
                self.blocks[source_type] = _Block(cfg, source_type)
            else:
                print(f"retriever: {source_type} index unavailable "
                      f"(build with: python -m src.agents.retriever build)")

    def bm25(self, source_type: str, query: str, k: int) -> list[str]:
        block = self.blocks[source_type]
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = block.bm25.get_scores(tokens)
        kk = min(k, len(scores))
        top_idx = np.argpartition(-scores, kk - 1)[:kk]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [block.doc_ids[i] for i in top_idx]

    def dense(self, source_type: str, query: str, k: int) -> list[str]:
        block = self.blocks[source_type]
        vec = self.model.encode(
            [self.cfg.embed_query_prefix + query], normalize_embeddings=True,
            convert_to_numpy=True).astype("float32")
        _scores, idx = block.faiss.search(np.ascontiguousarray(vec), k)
        return [block.doc_ids[i] for i in idx[0] if i >= 0]

    def fuse(self, source_type: str, queries: list[str],
             top: int | None = None) -> list[Candidate]:
        block = self.blocks[source_type]
        rankings: list[list[str]] = []
        for q in queries:
            rankings.append(self.bm25(source_type, q, self.cfg.n_per_list))
            rankings.append(self.dense(source_type, q, self.cfg.n_per_list))
        ranked = rrf(rankings, k=self.cfg.k_rrf,
                     top=top or self.cfg.n_fused_per_type)
        out: list[Candidate] = []
        for doc_id, score in ranked:
            r = block.rows[doc_id]
            out.append(Candidate(
                doc_id=doc_id,
                source=str(r.get("source", "")),
                source_type=source_type,  # type: ignore[arg-type]
                title=str(r.get("title", "")),
                abstract=str(r.get("abstract", "")),
                first_claim=str(r.get("first_claim", "")),
                url=str(r.get("url", "")),
                date=str(r.get("date", "")),
                labels=str(r.get("labels", "")),
                live=False,
                rrf_score=float(score),
            ))
        return out

    def _load_reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(self.cfg.rerank_model, device="cpu")
            if hasattr(self._reranker, "max_seq_length"):
                self._reranker.max_seq_length = self.cfg.max_seq_length
            elif hasattr(self._reranker, "max_length"):
                self._reranker.max_length = self.cfg.max_seq_length
        return self._reranker

    def rerank(self, summary: str, candidates: list[Candidate],
               top: int | None = None) -> list[Candidate]:
        """Cross-encoder rescoring of (summary, document) pairs -> top-N (architecture.md §7.4)."""
        if not candidates:
            return []
        model = self._load_reranker()
        pairs = [(summary, _candidate_text(c)) for c in candidates]
        scores = model.predict(pairs, batch_size=32, show_progress_bar=False)
        return sort_by_rerank(candidates, np.asarray(scores, dtype=float).tolist(),
                              top or self.cfg.n_rerank_per_type)

    def search(self, idea: Idea, live: bool = False) -> dict[str, list[Candidate]]:
        """{'patent': top10, 'paper': top10} after hybrid RRF + cross-encoder rerank."""
        if live:
            print("retriever: live lookup not implemented yet; local corpus only")
        queries = [q.text for q in idea.queries]
        out: dict[str, list[Candidate]] = {}
        for st in self.blocks:
            fused = self.fuse(st, queries)
            if self.cfg.use_reranker:
                out[st] = filter_by_rerank_score(
                    self.rerank(idea.summary, fused), self.cfg.rerank_min_score)
            else:
                out[st] = fused[: self.cfg.n_rerank_per_type]
        return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="src.agents.retriever")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build", help="build BM25+FAISS indexes for every available corpus")
    p_build.add_argument("source", nargs="?", choices=["patent"],
                         help="build only this source type (default: all available)")
    p_search = sub.add_parser("search", help="hybrid top-10 smoke test")
    p_search.add_argument("query")
    p_search.add_argument("--no-rerank", action="store_true",
                          help="show raw RRF order instead of reranked top-10")
    args = parser.parse_args()

    if args.cmd == "build":
        build_all(only=args.source)
    elif args.cmd == "search":
        import time
        retriever = Retriever()
        use_rerank = retriever.cfg.use_reranker and not args.no_rerank
        for source_type in retriever.blocks:
            fused = retriever.fuse(source_type, [args.query])  # top-30 RRF
            if use_rerank:
                t0 = time.perf_counter()
                ranked = retriever.rerank(args.query, fused)
                print(f"\n== {source_type} reranked top 10 for: {args.query!r} "
                      f"(rerank took {time.perf_counter() - t0:.2f}s) ==")
                for c in ranked:
                    print(f"rerank={c.rerank_score:.4f} rrf={c.rrf_score:.4f}  "
                          f"{c.doc_id}  [{c.date}] {c.labels}  {c.title[:80]!r}")
                    print(f"        {c.url}")
            else:
                print(f"\n== {source_type} (no rerank) top 10 for: {args.query!r} ==")
                for c in fused[:10]:
                    print(f"{c.rrf_score:.4f}  {c.doc_id}  [{c.date}] {c.labels}  {c.title[:80]!r}")
                    print(f"        {c.url}")


if __name__ == "__main__":
    main()
