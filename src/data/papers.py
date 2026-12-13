"""Papers corpus builder (OpenAlex -> data/processed/papers.parquet).

Same unified schema as the HUPD patent builder, so indexes/UI/report treat
papers identically. OpenAlex is used because it is scriptable end-to-end
(no bulk download), CC0, and carries DOIs — ``url`` becomes doi.org/... which
resolves to the publisher page (IEEE etc.) when a DOI exists.

Run from project root:  python -m src.data.papers
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG, load_env_file  # noqa: E402

API = "https://api.openalex.org/works"
# Local slice filter (title/abstract must hit at least one of these substrings).
SLICE_TERMS = (
    "medical image", "mri", "ct scan", "computed tomography", "tomography",
    "ultrasound", "x-ray", "xray", "radiolog", "pet scan", "mammograph",
    "fundus", "segmentation of medical", "medical segmentation",
)
PER_TERM_TARGET = 600
MAX_FETCH_PER_TERM = 1500
MIN_YEAR = 2013

COLUMNS = ["doc_id", "source", "source_type", "title", "abstract", "first_claim",
           "date", "labels", "url", "ext_id", "licence", "index_text"]


def rebuild_abstract(inv_index: dict | None) -> str:
    if not inv_index:
        return ""
    words: list[tuple[int, str]] = []
    for word, positions in inv_index.items():
        for pos in positions:
            words.append((pos, word))
    return " ".join(w for _pos, w in sorted(words))


def clean_doi(doi: str | None) -> str:
    doi = (doi or "").strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
            break
    return doi.strip().lower()


def work_url(work: dict) -> str:
    doi = clean_doi(work.get("doi"))
    if doi:
        return f"https://doi.org/{doi}"
    landing = ((work.get("primary_location") or {}).get("landing_page_url") or "").strip()
    return landing or (work.get("id") or "")


def passes_slice_filter(title: str, abstract: str) -> bool:
    text = f"{title} {abstract}".lower()
    return any(term in text for term in SLICE_TERMS)


def dedupe_key(row: dict) -> str:
    ext = (row.get("ext_id") or "").strip().lower()
    if ext.startswith("10."):  # a DOI
        return f"doi:{ext}"
    norm_title = re.sub(r"\s+", " ", (row.get("title") or "").lower().strip())
    return f"title:{norm_title}" if norm_title else row["doc_id"]


def work_to_row(work: dict) -> dict | None:
    abstract = " ".join(rebuild_abstract(work.get("abstract_inverted_index")).split())
    title = " ".join((work.get("title") or work.get("display_name") or "").split())
    if len(abstract) < 50 or not title or not passes_slice_filter(title, abstract):
        return None
    oa_id = (work.get("id") or "").rsplit("/", 1)[-1]
    if not oa_id:
        return None
    doi = clean_doi(work.get("doi"))
    topic = ((work.get("primary_topic") or {}).get("display_name")
             or ((work.get("topics") or [{}])[0].get("display_name") if work.get("topics") else None)
             or work.get("type") or "")
    date = work.get("publication_date") or f"{work.get('publication_year', '')}-01-01"
    return {
        "doc_id": f"oa:{oa_id}",
        "source": "openalex",
        "source_type": "paper",
        "title": title,
        "abstract": abstract,
        "first_claim": "",
        "date": str(date)[:10],
        "labels": str(topic)[:120],
        "url": work_url(work),
        "ext_id": doi or oa_id,
        "licence": "OpenAlex metadata (CC0); paper licence per publisher page",
        "index_text": f"{title}. {abstract}",
    }


def _fetch_page(params: dict, api_key: str | None) -> dict:
    query = dict(params)
    if api_key:
        query["api_key"] = api_key
    url = f"{API}?{urllib.parse.urlencode(query)}"
    req = urllib.request.Request(url, headers={"User-Agent": "PriorGraph/0.1 (prior-art explorer)"})
    last_exc: Exception | None = None
    for attempt in range(4):  # unauthenticated pool rate-limits: back off and retry
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception as exc:
            last_exc = exc
            if attempt < 3:
                wait = 2 * (2 ** attempt)
                print(f"  ! fetch retry in {wait}s ({type(exc).__name__})", flush=True)
                time.sleep(wait)
    raise last_exc  # type: ignore[misc]


def fetch_term(term: str, api_key: str | None, target: int) -> list[dict]:
    """Cursor-page one OpenAlex search term, keeping slice-passing works."""
    from datetime import datetime
    kept: list[dict] = []
    fetched, page_no = 0, 1
    while fetched < MAX_FETCH_PER_TERM and len(kept) < target:
        # Page-based paging works without an API key (cursor paging does not).
        params = {
            "search": term, "per-page": 100, "page": page_no,
            "filter": f"has_abstract:true,publication_year:{MIN_YEAR}-{datetime.now().year}",
            "select": "id,doi,title,display_name,abstract_inverted_index,publication_date,publication_year,primary_topic,topics,type,primary_location",
        }
        try:
            page = _fetch_page(params, api_key)
        except Exception as exc:
            print(f"  ! {term}: fetch failed ({type(exc).__name__}); stopping this term", flush=True)
            break
        results = page.get("results", [])
        if not results:
            break
        fetched += len(results)
        page_no += 1
        time.sleep(0.35)  # pace unauthenticated requests
        for work in results:
            row = work_to_row(work)
            if row:
                kept.append(row)
    return kept


def build() -> Path:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    load_env_file()
    api_key = os.environ.get("OPENALEX_API_KEY") or None
    print(f"OPENALEX_API_KEY: {'set' if api_key else 'not set (unauthenticated)'}")
    print(f"terms={len(CFG.paper_keywords)} target_total={CFG.max_papers} "
          f"per_term_target={PER_TERM_TARGET} min_year={MIN_YEAR}")

    rows_by_key: dict[str, dict] = {}
    if CFG.papers_parquet.exists():  # resume-merge: never shrink an existing corpus
        existing = pd.read_parquet(CFG.papers_parquet)
        for row in existing.to_dict("records"):
            rows_by_key[dedupe_key(row)] = row
        print(f"resuming with {len(rows_by_key)} existing papers from {CFG.papers_parquet.name}")
    for term in CFG.paper_keywords:
        term_rows = fetch_term(term, api_key, PER_TERM_TARGET)
        added = 0
        for row in term_rows:
            key = dedupe_key(row)
            if key not in rows_by_key:
                rows_by_key[key] = row
                added += 1
        print(f"term {term!r}: fetched-kept={len(term_rows)} new={added} total={len(rows_by_key)}", flush=True)
        if len(rows_by_key) >= CFG.max_papers:
            break
        time.sleep(0.2)  # be polite to the API

    df = pd.DataFrame(list(rows_by_key.values()), columns=COLUMNS)
    df = df.drop_duplicates("doc_id", keep="first")
    if len(df) > CFG.max_papers:
        df = df.sample(CFG.max_papers, random_state=CFG.sample_seed)
    df = df.sort_values("doc_id").reset_index(drop=True)

    CFG.processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CFG.papers_parquet, index=False)

    print("\n--- build summary ---")
    print(f"wrote: {CFG.papers_parquet}")
    print(f"final_rows={len(df)} cap={CFG.max_papers}")
    print(f"with_doi={int(df['ext_id'].str.startswith('10.').sum())}")
    print("top labels:", df["labels"].value_counts().head(8).to_dict())
    print("\n--- 5 sample rows ---")
    for _, r in df.sample(min(5, len(df)), random_state=CFG.sample_seed).iterrows():
        print(f"{r['doc_id']} | {r['date']} | {r['labels'][:40]!r} | {r['title'][:70]!r} | {r['url'][:70]}")
    assert list(df.columns) == COLUMNS and len(df) > 0 and not df["doc_id"].duplicated().any()
    return CFG.papers_parquet


if __name__ == "__main__":
    build()
