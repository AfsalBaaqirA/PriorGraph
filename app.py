"""PriorGraph Streamlit UI (architecture.md §8.7 + timeline/summary design).

Explore: idea -> hybrid retrieval (top-15 patents, top-15 live arXiv papers)
-> Plotly timeline (date x-axis, patent/paper lanes, bubble size = relevance).
Click a bubble (or pick from the dropdown, kept in sync) -> detail panel with
direct source link, a globally-cached AI summary of the document, and a
quote-verified personal relevance note. Summaries generate only on click and
are cached in SQLite (WAL) keyed by document — never per user — so repeat
clicks cost zero LLM calls. User ideas are hashed, never stored/logged raw.
"""
import hashlib
import json
import time
import uuid

import plotly.graph_objects as go
import streamlit as st

from src.agents.critic import verified_quotes
from src.agents.retriever import Retriever
from src.config import CFG, load_env_file
from src.data.arxiv import search_arxiv
from src.db import (connect_db, create_run, get_relevance, get_run,
                    get_summary, purge_expired_runs, set_relevance, set_summary)
from src.llm import (RELEVANCE_PROMPT_VERSION, SUMMARY_PROMPT_VERSION,
                     LLMUnavailable, generate_relevance, generate_summary)
from src.orchestrator import run_detailed
from src.agents.parser import parse_idea_or_raw, raw_query
from src.schemas import Candidate

load_env_file()
TOP_PER_LANE = 15
SUMMARY_LIMIT_PER_HOUR = 20

st.set_page_config(page_title="PriorGraph — Prior-Art Explorer", layout="wide")
st.title("PriorGraph — Prior-Art Explorer")
st.warning(
    "Exploration tool, not legal advice. Don't paste a real unpublished invention: "
    "free LLM tiers may log or train on inputs. Your idea text is hashed and never "
    "stored or logged in plain form.",
    icon="⚠️",
)


@st.cache_resource(show_spinner="Loading retriever (embeddings + indexes)…")
def get_retriever() -> Retriever:
    return Retriever()


ss = st.session_state
for key, default in [
    ("results", None), ("run_token", None), ("idea_hash", None),
    ("idea_text", ""), ("doc_select", 0), ("_pending_select", None),
    ("summary_times", []), ("summary_failed", set()), ("generating", None),
    ("parsed", None), ("parse_fallback", False), ("use_expansion", True),
    ("report_outcome", None),
]:
    ss.setdefault(key, default)

# --- restore a shared run (?run=<token>) --------------------------------------
try:
    conn = connect_db()
    purge_expired_runs(conn)
    token_from_url = st.query_params.get("run")
    if token_from_url and ss["results"] is None:
        run_row = get_run(conn, token_from_url)
        if run_row and isinstance(run_row["results"], list) and run_row["results"] \
                and isinstance(run_row["results"][0], dict) and "doc_id" in run_row["results"][0]:
            ss["results"], ss["run_token"] = run_row["results"], token_from_url
            ss["idea_hash"] = run_row["idea_hash"]
    conn.close()
except Exception:
    pass


def ensure_data_ready() -> None:
    """First-run setup: build corpus + indexes only if missing, else skip.

    Checks for data/processed/patents.parquet and the patents index trio.
    Missing corpus -> src.data.hupd build; missing indexes -> retriever build.
    """
    index_files = [CFG.index_dir / f"patents.{ext}"
                   for ext in ("faiss", "bm25.pkl", "doc_ids.npy")]
    corpus_ok = CFG.patents_parquet.exists()
    index_ok = all(p.exists() for p in index_files)
    if corpus_ok and index_ok:
        return
    try:
        with st.status("First-run setup (one-off ~5 GB download, then cached locally)…",
                       expanded=True) as status:
            if not corpus_ok:
                st.write("Building patent corpus…")
                from src.data.hupd import build as build_corpus
                build_corpus()
            if not index_ok:
                st.write("Building BM25 + FAISS search indexes…")
                from src.agents.retriever import build_all
                build_all()
            status.update(label="Setup complete", state="complete")
    except Exception as exc:
        st.error(f"First-run setup failed ({type(exc).__name__}). "
                 "Check your connection / HF_TOKEN in .env, then reload this page to retry.")
        st.stop()


ensure_data_ready()


def _norm_idea(text: str) -> str:
    return " ".join(text.lower().split())


def _rate_ok() -> bool:
    now = time.time()
    ss["summary_times"] = [t for t in ss["summary_times"] if now - t < 3600]
    return len(ss["summary_times"]) < SUMMARY_LIMIT_PER_HOUR


idea_input = st.text_area(
    "Describe your invention idea in plain language",
    value=ss["idea_text"], height=110,
    placeholder="e.g. A wearable patch that measures sweat conductivity and warns when hydration drops…",
)

st.checkbox("Use AI query expansion (parser → features + search queries)",
            key="use_expansion")

if st.button("Explore", type="primary"):
    idea = idea_input.strip()
    if len(idea) < 20:
        st.error("Please enter a slightly longer description (≥ 20 characters).")
    else:
        ss["idea_text"] = idea
        idea_hash = hashlib.sha256(_norm_idea(idea).encode()).hexdigest()
        run_token = uuid.uuid4().hex
        results: list[dict] = []

        # Parser: expanded queries + summary for reranking (raw fallback if LLM unavailable)
        if ss["use_expansion"]:
            with st.spinner("Parsing idea into features & queries…"):
                parsed, parse_fb = parse_idea_or_raw(idea)
        else:
            parsed, parse_fb = raw_query(idea), False
        ss["parsed"] = parsed.model_dump()
        ss["parse_fallback"] = parse_fb
        if parse_fb:
            st.warning("AI parsing unavailable — searched with your raw text instead.")
        queries = [q.text for q in parsed.queries] or [idea]
        rerank_text = parsed.summary or idea
        arxiv_query = " ".join(queries[:3])

        try:
            retriever = get_retriever()
            fused = retriever.fuse("patent", queries)
            ranked = retriever.rerank(rerank_text, fused, top=TOP_PER_LANE)
            for i, c in enumerate(ranked, 1):
                d = c.model_dump()
                d.update(lane="Patent", lane_rank=i)
                results.append(d)
        except Exception as exc:
            st.error(f"Patent search failed ({type(exc).__name__}). See logs.")

        try:
            papers = search_arxiv(arxiv_query, max_results=TOP_PER_LANE)
            cands = [Candidate(
                doc_id=p["doc_id"], source=p["source"], source_type="paper",
                title=p["title"], abstract=p["abstract"], first_claim="",
                url=p["url"], date=p["date"], labels=p["labels"]) for p in papers]
            if cands:
                ranked_papers = get_retriever().rerank(rerank_text, cands, top=TOP_PER_LANE)
                for i, c in enumerate(ranked_papers, 1):
                    d = c.model_dump()
                    d.update(lane="Paper", lane_rank=i)
                    results.append(d)
        except Exception:
            st.warning("Live arXiv paper search unavailable right now; showing patents only.")

        for i, d in enumerate(results):
            d["timeline_index"] = i
        ss["results"], ss["run_token"], ss["idea_hash"] = results, run_token, idea_hash
        ss["doc_select"], ss["_pending_select"] = 0, None
        ss["summary_failed"] = set()
        ss["report_outcome"] = None  # new idea invalidates any previous report
        try:
            conn = connect_db()
            create_run(conn, run_token, idea_hash, results)
            conn.close()
        except Exception:
            pass
        st.caption(f"Share this run: ?run={run_token} (no login needed; stored 30 days, idea hashed)")


def _event_index(event) -> int | None:
    try:
        points = event["selection"]["points"]
        if points:
            p = points[0]
            if p.get("customdata") is not None:
                return int(p["customdata"])
            return int(p["point_index"])
    except Exception:
        return None
    return None


results = ss.get("results")
if results:
    if ss.get("parsed"):
        p = ss["parsed"]
        with st.expander("Parsed idea — features & search queries"):
            if p.get("title"):
                st.markdown(f"**{p['title']}**")
            if p.get("summary"):
                st.write(p["summary"])
            if p.get("features"):
                st.markdown("**Features:** " + " · ".join(f["text"] for f in p["features"]))
            for q in p.get("queries", []):
                st.markdown(f"- `{q['style']}` {q['text']}")
            if ss.get("parse_fallback"):
                st.caption("Parser unavailable — raw-text search was used.")

    # --- timeline -------------------------------------------------------------
    dates, lanes, sizes, hover = [], [], [], []
    scores = [d.get("rerank_score") if d.get("rerank_score") is not None else d.get("rrf_score", 0)
              for d in results]
    lo, hi = (min(scores), max(scores)) if scores else (0.0, 1.0)
    for d in results:
        dates.append(d.get("date") or "2017-01-01")
        lanes.append(d["lane"])
        s = d.get("rerank_score") if d.get("rerank_score") is not None else d.get("rrf_score", 0)
        sizes.append(10 + (40 * (s - lo) / (hi - lo) if hi > lo else 20))
        hover.append(f"{d['lane']} #{d['lane_rank']}: {d['title'][:80]}<br>{d['doc_id']}")

    fig = go.Figure(go.Scatter(
        x=dates, y=lanes, mode="markers",
        marker=dict(size=sizes, sizemode="area", sizeref=800,
                    color=scores, colorscale="Viridis", showscale=True,
                    colorbar=dict(title="rerank score")),
        customdata=[d["timeline_index"] for d in results],
        hovertemplate="%{hovertext}<extra></extra>", hovertext=hover,
    ))
    fig.update_layout(
        title="Related patents & papers over time (bubble size/colour = relevance)",
        xaxis_title="Filing / publication date", yaxis_title="",
        height=360, margin=dict(l=10, r=10, t=50, b=10))
    try:
        event = st.plotly_chart(fig, width="stretch",
                                on_select="rerun", selection_mode="points")
    except TypeError:
        event = st.plotly_chart(fig, width="stretch")
    picked = _event_index(event)
    if picked is not None and 0 <= picked < len(results):
        ss["_pending_select"] = picked

    if ss.get("_pending_select") is not None:
        ss["doc_select"] = ss.pop("_pending_select")

    labels = [f"{d['lane']} #{d['lane_rank']} — {d['title'][:70]}" for d in results]
    sel = st.selectbox("Document (or click a bubble above)", range(len(results)),
                       index=min(ss["doc_select"], len(results) - 1),
                       format_func=lambda i: labels[i], key="doc_select")
    doc = results[sel]

    # --- detail panel -----------------------------------------------------------
    st.subheader(doc["title"] or doc["doc_id"])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lane rank", f"{doc['lane']} #{doc['lane_rank']}")
    m2.metric("Date", doc.get("date") or "—")
    m3.metric("Rerank score", f"{doc['rerank_score']:.3f}" if doc.get("rerank_score") is not None else "—")
    m4.metric("Source", doc.get("source", "—"))
    if doc.get("url"):
        link_label = "Open on arXiv ↗" if doc["source"] == "arxiv" else "Open original ↗"
        st.link_button(link_label, doc["url"])
    if doc.get("labels"):
        st.caption(f"Labels: {doc['labels']}")
    with st.expander("Abstract", expanded=False):
        st.write(doc.get("abstract") or "—")
    if doc.get("first_claim"):
        with st.expander("First claim", expanded=False):
            st.write(doc["first_claim"])

    # --- AI summary of the paper (global cache; generated only on click) -------
    st.markdown("### AI summary")
    conn = connect_db()
    cached = get_summary(conn, doc["doc_id"], SUMMARY_PROMPT_VERSION)
    if cached:
        st.markdown(cached["summary"])
        st.caption(f"cached · model={cached['model']} · prompt={SUMMARY_PROMPT_VERSION}")
    elif doc["doc_id"] in ss["summary_failed"]:
        st.info("AI summary unavailable for this document (no LLM provider configured/reachable).")
        if st.button("Retry summary"):
            ss["summary_failed"].discard(doc["doc_id"])
            st.rerun()
    elif not _rate_ok():
        st.warning(f"Per-session summary limit reached ({SUMMARY_LIMIT_PER_HOUR}/hour). "
                   "The abstract above is still available.")
    elif ss.get("generating") == doc["doc_id"]:
        st.info("Summary already generating in this session…")
    else:
        ss["generating"] = doc["doc_id"]
        try:
            with st.spinner("Generating summary (once only — then cached for everyone)…"):
                summary_text, model_used = generate_summary(doc)
            set_summary(conn, doc["doc_id"], model_used, SUMMARY_PROMPT_VERSION, summary_text)
            ss["summary_times"].append(time.time())
            st.markdown(summary_text)
            st.caption(f"generated by {model_used} · cached globally by document")
        except LLMUnavailable:
            ss["summary_failed"].add(doc["doc_id"])
            st.info("AI summary unavailable: no LLM provider configured (see .env FAST_CHAIN) "
                    "or all providers rate-limited. Abstract shown above.")
        except Exception:
            ss["summary_failed"].add(doc["doc_id"])
            st.info("AI summary unavailable right now. Abstract shown above.")
        finally:
            ss["generating"] = None

    # --- personal relevance (per-idea cache, quote-verified) --------------------
    st.markdown("### Why this matters to your idea")
    idea_hash = ss.get("idea_hash")
    rel = get_relevance(conn, idea_hash, doc["doc_id"], RELEVANCE_PROMPT_VERSION) if idea_hash else None
    if rel:
        st.markdown(rel["markdown"])
        for q in rel["quotes"]:
            st.markdown(f"> “{q}”")
        st.caption(f"cached · model={rel['model']} · quotes verified verbatim")
    elif not ss.get("idea_text"):
        st.info("Relevance notes are generated for the idea entered in this session. "
                "Re-enter your idea to generate them for shared runs.")
    elif doc["doc_id"] in ss["summary_failed"]:
        st.info("Relevance note unavailable (LLM/provider issue — see summary section).")
    else:
        try:
            with st.spinner("Generating relevance note from verified quotes…"):
                markdown_rel, raw_quotes, model_used = generate_relevance(ss["idea_text"], doc)
            quotes_ok = verified_quotes(
                raw_quotes, [doc.get("title", ""), doc.get("abstract", ""), doc.get("first_claim", "")])
            if markdown_rel and quotes_ok:
                set_relevance(conn, idea_hash, doc["doc_id"], model_used,
                              RELEVANCE_PROMPT_VERSION, markdown_rel, quotes_ok)
                ss["summary_times"].append(time.time())
                st.markdown(markdown_rel)
                for q in quotes_ok:
                    st.markdown(f"> “{q}”")
            else:
                st.info("No quote-verifiable relevance note could be generated for this document.")
        except LLMUnavailable:
            ss["summary_failed"].add(doc["doc_id"])
            st.info("Relevance unavailable: no LLM provider configured/reachable.")
        except Exception:
            st.info("Relevance unavailable right now.")
    conn.close()
    st.caption("Exploration only, not legal advice. Sources: HUPD patent applications (2017, "
               "medical-imaging slice) and live arXiv metadata.")
else:
    st.info("Enter an idea above and click **Explore** to see related patents and papers on a timeline.")

# --- full prior-art report (orchestrator: judge + critic + writer) -------------
st.divider()
st.subheader("Full prior-art report")
st.caption("Runs the full pipeline on the idea above: feature-by-feature judging of the "
           "top patents/papers, verbatim quote verification, then the 3-section report. "
           "Repeat runs on the same idea are served from the LLM cache.")
if st.button("Generate full report", type="secondary", key="gen_report"):
    idea_now = idea_input.strip()
    if len(idea_now) < 20:
        st.error("Enter an idea (≥ 20 characters) above, then generate the report.")
    else:
        with st.spinner("Judging top results feature-by-feature and verifying quotes…"):
            outcome = run_detailed(idea_now, expansion=bool(ss["use_expansion"]),
                                   retriever=get_retriever())
        ss["report_outcome"] = {
            "report": outcome.report.model_dump(),
            "run_token": outcome.run_token,
            "metrics": outcome.metrics,
            "parse_fallback": outcome.parse_fallback,
        }
        ss["idea_text"] = idea_now

_outcome = ss.get("report_outcome")
if _outcome:
    _report = _outcome["report"]
    if _outcome["parse_fallback"]:
        st.warning("Parser unavailable during this run — raw-text search was used.")
    st.markdown("#### 1. Possibly already patented or published")
    _rows = _report["possibly_patented_or_published"]
    if _rows:
        import pandas as pd
        _df = pd.DataFrame([
            {"feature": r["feature"], "label": r["label"], "document": r["title"],
             "doc_id": r["doc_id"], "source_type": r["source_type"],
             "quote": r["quote"], "link": r["url"]} for r in _rows])
        st.dataframe(_df, width="stretch", hide_index=True,
                     column_config={"link": st.column_config.LinkColumn("Link")})
    else:
        st.write("No verified overlaps in the judged results.")
    st.markdown("#### 2. Related work that could speed you up")
    st.markdown(_report["related_work_markdown"] or "—")
    st.markdown("#### 3. Open space")
    st.markdown(_report["open_space_markdown"] or "—")
    if _report.get("open_space"):
        st.caption("Features with no verified coverage: " + ", ".join(_report["open_space"]))
    st.caption(_report["disclaimer"])
    with st.expander("Run metrics (quote verification, judging)"):
        st.json(_outcome["metrics"])
        st.caption(f"run_token={_outcome['run_token']}")
