"""FastAPI backend for the React frontend (architecture.md §8.7 successor).

Endpoints wrap the existing Python pipeline (retriever / parser / judge /
critic / writer / db) — no business logic lives here. Blocking work runs in
FastAPI's threadpool (plain ``def`` endpoints). First-run corpus/index builds
happen in a background thread at startup; poll ``/api/status`` for readiness.

Run:  uvicorn src.api:app --port 8000   (from project root)
"""
import hashlib
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agents.critic import verified_quotes
from src.agents.parser import parse_idea_or_raw, raw_query
from src.config import CFG, load_env_file
from src.db import (connect_db, create_run, get_relevance, get_run, get_summary,
                    purge_expired_runs, set_relevance, set_summary)
from src.slices.router import SliceRouter
from src.sources.arxiv import ArxivAdapter
from src.llm import (RELEVANCE_PROMPT_VERSION, SUMMARY_PROMPT_VERSION,
                     LLMUnavailable, generate_relevance, generate_summary)
from src.agents.retriever import filter_by_rerank_score
from src.schemas import Candidate

load_env_file()
log = logging.getLogger(__name__)
TOP_PER_LANE = 15
SUMMARY_LIMIT_PER_HOUR = 20

app = FastAPI(title="PriorGraph API")

_DEV_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


def _allowed_origins() -> list[str]:
    load_env_file()
    raw = os.environ.get("ALLOWED_ORIGINS", "")
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]
    for dev in _DEV_ORIGINS:
        if dev not in origins:
            origins.append(dev)
    return origins


load_env_file()
_origin_regex = (os.environ.get("ALLOWED_ORIGIN_REGEX") or "").strip() or None
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_origin_regex=_origin_regex,
    allow_methods=["*"], allow_headers=["*"],
)

_retriever = None
_retriever_lock = threading.Lock()
_build_state: dict = {"building": False, "ready": False, "error": None}
_gen_times: dict[str, deque] = defaultdict(deque)
_router: SliceRouter | None = None
_slice_retrievers: dict[str, object] = {}


def _index_files() -> list[Path]:
    return [CFG.index_dir / f"patents.{ext}" for ext in ("vectors.npy", "bm25.pkl", "doc_ids.npy")]


def data_ready() -> bool:
    return CFG.patents_parquet.exists() and all(p.exists() for p in _index_files())


def _background_build() -> None:
    _build_state.update(building=True, error=None)
    try:
        # Persistent data lives in an HF Storage Bucket: pull the base corpus +
        # indexes first when the local disk is empty (no-op without the env var).
        from src.data.hub import ensure_base_data
        ensure_base_data(CFG)
        if not CFG.patents_parquet.exists():
            from src.data.hupd import build as build_corpus
            build_corpus()
        if not all(p.exists() for p in _index_files()):
            from src.agents.retriever import build_all
            build_all()
        _build_state.update(building=False, ready=True)
    except Exception as exc:  # surfaced via /api/status
        _build_state.update(building=False, ready=False, error=f"{type(exc).__name__}: {exc}")
        log.exception("background corpus/index build failed")


def ensure_data_ready() -> bool:
    """Pull the base corpus from the HF bucket when missing (synchronous).

    Serverless hosts (Vercel) may freeze/kill the startup background thread
    between requests, so readiness is also enforced inline: the first
    /api/status poll or retriever load downloads + verifies the base files
    (18 MB) inside the request instead of relying on that thread.
    """
    if data_ready():
        _build_state.update(ready=True, error=None)
        return True
    try:
        from src.data.hub import ensure_base_data
        ensure_base_data(CFG)
    except Exception as exc:  # surfaced via /api/status
        _build_state.update(building=False, ready=False,
                            error=f"{type(exc).__name__}: {exc}")
        log.warning("base data download failed: %s", exc)
        return False
    ready = data_ready()
    _build_state.update(ready=ready,
                        error=None if ready else _build_state.get("error"))
    return ready


@app.on_event("startup")
def _startup() -> None:
    load_env_file()
    if data_ready():
        _build_state["ready"] = True
    else:
        threading.Thread(target=_background_build, daemon=True).start()


def get_retriever():
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                ensure_data_ready()
                from src.agents.retriever import Retriever
                _retriever = Retriever()
    return _retriever


def get_router() -> SliceRouter:
    global _router
    if _router is None:
        _router = SliceRouter()
    return _router


def get_slice_retriever(bundle):
    cached = _slice_retrievers.get(bundle.slice_id)
    if cached is None:
        cached = get_router().store.load_retriever(
            bundle, embedder=get_retriever().model)
        _slice_retrievers[bundle.slice_id] = cached
    return cached


def _rate_ok(client: str) -> bool:
    dq = _gen_times[client]
    now = time.time()
    while dq and now - dq[0] >= 3600:
        dq.popleft()
    return len(dq) < SUMMARY_LIMIT_PER_HOUR


def _rate_stamp(client: str) -> None:
    _gen_times[client].append(time.time())


class ExploreRequest(BaseModel):
    idea: str = Field(min_length=20)
    use_expansion: bool = True


class DocIn(BaseModel):
    doc_id: str
    source: str = ""
    source_type: str = "patent"
    title: str = ""
    abstract: str = ""
    first_claim: str = ""
    url: str = ""
    date: str = ""
    labels: str = ""


class SummaryRequest(BaseModel):
    doc: DocIn


class RelevanceRequest(BaseModel):
    doc: DocIn
    idea: str | None = None
    run_token: str | None = None


class ReportRequest(BaseModel):
    idea: str = Field(min_length=20)
    use_expansion: bool = True


@app.get("/health")
@app.get("/api/health")
def health():
    database: bool | None = None
    if os.environ.get("DATABASE_URL"):
        conn = None
        try:
            conn = connect_db()
            conn.execute("SELECT 1")
            database = True
        except Exception as exc:
            database = False
            log.warning("database check failed: %s", exc)
        finally:
            if conn is not None:
                conn.close()
    return {"ok": database is not False, "data_ready": data_ready(),
            "database": database}


@app.get("/api/status")
def status():
    ready = data_ready() or _build_state["ready"]
    if not ready and not _build_state["building"]:
        # No background build is running (e.g. a fresh serverless instance):
        # pull the base corpus from the bucket now, inside this request.
        ready = ensure_data_ready()
    return {"ready": ready,
            "building": _build_state["building"], "error": _build_state["error"]}


@app.post("/api/explore")
def explore(req: ExploreRequest):
    idea_text = req.idea.strip()
    idea_hash = hashlib.sha256(" ".join(idea_text.lower().split()).encode()).hexdigest()
    if req.use_expansion:
        parsed, parse_fb = parse_idea_or_raw(idea_text)
    else:
        parsed, parse_fb = raw_query(idea_text), False
    queries = [q.text for q in parsed.queries] or [idea_text]
    rerank_text = parsed.summary or idea_text

    # Idea-driven slice routing: reuse a ready local slice when one matches;
    # otherwise a background build starts and this request falls back below.
    route = get_router().resolve(idea_text, parsed, use_expansion=req.use_expansion)
    slice_retriever = (get_slice_retriever(route.bundle)
                       if route.status == "ready" and route.bundle else None)

    retriever = slice_retriever or get_retriever()
    results: list[dict] = []
    papers_error = None
    if "patent" in retriever.blocks:
        fused = retriever.fuse("patent", queries)
        ranked_patents = filter_by_rerank_score(
            retriever.rerank(rerank_text, fused, top=TOP_PER_LANE), CFG.rerank_min_score)
        for i, c in enumerate(ranked_patents, 1):
            d = c.model_dump(); d.update(lane="Patent", lane_rank=i); results.append(d)

    try:
        if slice_retriever is not None and "paper" in slice_retriever.blocks:
            fused_papers = slice_retriever.fuse("paper", queries)
            ranked_papers = filter_by_rerank_score(
                slice_retriever.rerank(rerank_text, fused_papers, top=TOP_PER_LANE),
                CFG.rerank_min_score)
        else:
            # Slice still building (or no paper block): ephemeral one-page arXiv
            # results for immediacy; the background build persists them locally.
            papers = ArxivAdapter().search_live(" ".join(queries[:3]), max_results=TOP_PER_LANE)
            cands = [Candidate(doc_id=p["doc_id"], source=p["source"], source_type="paper",
                               title=p["title"], abstract=p["abstract"], url=p["url"],
                               date=p["date"], labels=p["labels"]) for p in papers]
            ranked_papers = filter_by_rerank_score(
                retriever.rerank(rerank_text, cands, top=TOP_PER_LANE), CFG.rerank_min_score) if cands else []
        for i, c in enumerate(ranked_papers, 1):
            d = c.model_dump(); d.update(lane="Paper", lane_rank=i); results.append(d)
    except Exception as exc:
        papers_error = f"papers search unavailable ({type(exc).__name__})"

    for i, d in enumerate(results):
        d["timeline_index"] = i
    run_token = uuid.uuid4().hex
    conn = connect_db()
    try:
        purge_expired_runs(conn)
        create_run(conn, run_token, idea_hash, results)
    finally:
        conn.close()
    return {"run_token": run_token, "parsed": parsed.model_dump(),
            "parse_fallback": parse_fb, "results": results, "papers_error": papers_error,
            "rerank_min_score": CFG.rerank_min_score, "slice": route.as_dict()}


@app.get("/api/slices/{slice_id}/status")
def slice_status(slice_id: str):
    return get_router().status(slice_id)


@app.get("/api/runs/{run_token}")
def get_shared_run(run_token: str):
    conn = connect_db()
    try:
        row = get_run(conn, run_token)
    finally:
        conn.close()
    if not row or not isinstance(row["results"], list) or not row["results"] \
            or "doc_id" not in row["results"][0]:
        raise HTTPException(status_code=404, detail="run not found or expired")
    return {"run_token": run_token, "idea_hash": row["idea_hash"], "results": row["results"]}


@app.post("/api/summary")
def summary(req: SummaryRequest, request: Request):
    doc = req.doc.model_dump()
    conn = connect_db()
    try:
        cached = get_summary(conn, doc["doc_id"], SUMMARY_PROMPT_VERSION)
        if cached:
            return {"summary": cached["summary"], "model": cached["model"], "cached": True}
        client = request.client.host if request.client else "unknown"
        if not _rate_ok(client):
            raise HTTPException(status_code=429, detail="per-session summary limit reached")
        try:
            text, model = generate_summary(doc)
        except LLMUnavailable:
            raise HTTPException(status_code=503, detail="LLM unavailable")
        set_summary(conn, doc["doc_id"], model, SUMMARY_PROMPT_VERSION, text)
        _rate_stamp(client)
        return {"summary": text, "model": model, "cached": False}
    finally:
        conn.close()


@app.post("/api/relevance")
def relevance(req: RelevanceRequest, request: Request):
    doc = req.doc.model_dump()
    conn = connect_db()
    try:
        idea_hash = None
        if req.run_token:
            row = get_run(conn, req.run_token)
            if row:
                idea_hash = row["idea_hash"]
        if req.idea:
            idea_hash = hashlib.sha256(
                " ".join(req.idea.lower().split()).encode()).hexdigest()
        if not idea_hash:
            raise HTTPException(status_code=400, detail="idea or run_token required")
        cached = get_relevance(conn, idea_hash, doc["doc_id"], RELEVANCE_PROMPT_VERSION)
        if cached:
            return {"markdown": cached["markdown"], "quotes": cached["quotes"],
                    "model": cached["model"], "cached": True}
        if not req.idea:
            raise HTTPException(status_code=400,
                                detail="enter the original idea to generate relevance for a shared run")
        client = request.client.host if request.client else "unknown"
        if not _rate_ok(client):
            raise HTTPException(status_code=429, detail="per-session generation limit reached")
        try:
            markdown_rel, raw_quotes, model = generate_relevance(req.idea, doc)
        except LLMUnavailable:
            raise HTTPException(status_code=503, detail="LLM unavailable")
        quotes_ok = verified_quotes(
            raw_quotes, [doc.get("title", ""), doc.get("abstract", ""), doc.get("first_claim", "")])
        if not (markdown_rel and quotes_ok):
            return {"markdown": "", "quotes": [], "model": model, "cached": False,
                    "unavailable": "no quote-verifiable relevance could be generated"}
        set_relevance(conn, idea_hash, doc["doc_id"], model,
                      RELEVANCE_PROMPT_VERSION, markdown_rel, quotes_ok)
        _rate_stamp(client)
        return {"markdown": markdown_rel, "quotes": quotes_ok, "model": model, "cached": False}
    finally:
        conn.close()


@app.post("/api/report")
def report(req: ReportRequest):
    from src.orchestrator import run_detailed
    route = get_router().resolve(req.idea.strip(), None, use_expansion=req.use_expansion)
    retriever = (get_slice_retriever(route.bundle)
                 if route.status == "ready" and route.bundle else get_retriever())
    outcome = run_detailed(req.idea.strip(), expansion=req.use_expansion,
                           retriever=retriever)
    return {"report": outcome.report.model_dump(), "run_token": outcome.run_token,
            "metrics": outcome.metrics, "parse_fallback": outcome.parse_fallback,
            "skipped_judge": outcome.skipped_judge, "slice": route.as_dict()}


# Production: serve the built React frontend from the same process when present.
_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if _DIST.exists():
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="frontend")
