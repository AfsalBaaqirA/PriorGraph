"""HUPD patent slice builder: HF tarballs -> data/processed/patents.parquet.

Locked slice (Step 5, notebooks/01): medical imaging, main-label CPC prefixes
CFG.cpc_prefixes, filing year(s) CFG.year_range, capped at CFG.max_patents.

Run from project root:  python -m src.data.hupd   (or: python src/data/hupd.py)
Tarballs are streamed, never extracted; only wanted application JSONs are parsed.
"""
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG, norm_cpc  # noqa: E402

REPO_ID = "HUPD/hupd"
COLUMNS = ["doc_id", "source", "source_type", "title", "abstract", "first_claim",
           "date", "labels", "url", "ext_id", "licence", "index_text"]
LICENCE = "HUPD (Harvard USPTO Patent Dataset); treat as CC BY-NC-SA 4.0 (see architecture.md §15)"


def hf_token() -> str | None:
    """HF_TOKEN from environment, else project .env (value never printed)."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip('"').strip("'") or None
    return None


def norm_ws(text: str) -> str:
    return " ".join((text or "").split())


def first_claim(claims: str, limit: int = 1500) -> str:
    """Extract claim 1 from HUPD's single claims string (heuristic, notebook-proven)."""
    m = re.match(r"\s*1\s*[\.\)]\s*(.*?)(?=\s+2\s*[\.\)]\s+[A-Z]|$)", claims or "", re.S)
    text = m.group(1) if m else (claims or "")
    return norm_ws(text)[:limit]


def iso_date(raw: str) -> str:
    raw = str(raw or "")
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}" if len(raw) == 8 and raw.isdigit() else raw


FEATHER_NAME = "hupd_metadata_2022-02-22.feather"


def _ensure_remote_raw(rel: str) -> Path | None:
    """Fetch a raw file from configured remote storage (Blob/HF), else None."""
    try:
        from src.data.hub import ensure_raw_file

        return ensure_raw_file(rel, CFG)
    except Exception:
        return None


def ensure_feather(feather: Path | None = None) -> Path:
    """Return the metadata feather path, downloading it once if missing.

    Prefers our own remote storage copy (Vercel Blob / HF bucket, published by
    scripts/publish_base.py); falls back to the official HUPD repo.
    """
    feather = Path(feather) if feather else CFG.meta_feather
    if feather.exists():
        return feather
    remote = _ensure_remote_raw(f"raw/hf/{FEATHER_NAME}")
    if remote is not None:
        return remote
    return Path(hf_hub_download(
        REPO_ID, FEATHER_NAME, repo_type="dataset",
        local_dir=str(CFG.raw_dir), token=hf_token()))


def _slice_mask(meta, cpc_prefixes, year_range, keywords=()):
    years = pd.to_datetime(meta["filing_date"]).dt.year
    mask = years.between(year_range[0], year_range[1])
    prefixes = tuple(norm_cpc(p) for p in cpc_prefixes)
    if prefixes:
        mask = mask & meta["main_cpc_label"].map(norm_cpc).str.startswith(prefixes)
    elif keywords:
        title = meta["invention_title"].astype(str).str.lower() if "invention_title" in meta else meta["application_number"].astype(str)
        kw_mask = title.str.contains("|".join(re.escape(str(k).lower()) for k in keywords), regex=True)
        mask = mask & kw_mask
    return mask


def select_application_ids(cpc_prefixes, year_range, keywords=(), feather: Path | None = None,
                           download: bool = True) -> tuple[set[str], int]:
    """Application numbers in (years x main-CPC prefixes), from the metadata feather.

    With no prefixes, falls back to invention-title keyword matching.
    """
    feather_path = Path(feather) if feather else CFG.meta_feather
    if not feather_path.exists():
        if not download:
            return set(), 0
        feather_path = ensure_feather(feather_path)
    meta = pd.read_feather(feather_path, columns=["application_number", "filing_date",
                                                  "main_cpc_label", "invention_title"])
    mask = _slice_mask(meta, cpc_prefixes, year_range, keywords)
    wanted = set(meta.loc[mask, "application_number"].astype(str))
    return wanted, int(mask.sum())


def count_candidates(cpc_prefixes, year_range, keywords=(), feather: Path | None = None) -> int | None:
    """Candidate count from the local feather only (None if not downloaded yet)."""
    feather_path = Path(feather) if feather else CFG.meta_feather
    if not feather_path.exists():
        return None
    _wanted, n = select_application_ids(cpc_prefixes, year_range, keywords,
                                        feather=feather_path, download=False)
    return n


def wanted_ids() -> tuple[set[str], int]:
    """Application numbers for the locked CFG slice (original builder behaviour)."""
    return select_application_ids(CFG.cpc_prefixes_norm, CFG.year_range)


def download_year_tars(years=None) -> list[Path]:
    """Year tarballs: local cache -> remote storage (Blob/HF) -> official repo."""
    if years is None:
        years = range(CFG.year_range[0], CFG.year_range[1] + 1)
    cached = cached_year_tars()
    paths = []
    for year in years:
        if year in cached:
            paths.append(cached[year])
            continue
        remote = _ensure_remote_raw(f"raw/hf/data/{year}.tar.gz")
        if remote is not None:
            paths.append(remote)
            continue
        path = hf_hub_download(
            REPO_ID, f"data/{year}.tar.gz", repo_type="dataset",
            local_dir=str(CFG.raw_dir), token=hf_token())
        paths.append(Path(path))
    return paths


def cached_year_tars() -> dict[int, Path]:
    """Years whose tarball is already downloaded under data/raw/hf/data/."""
    out = {}
    data_dir = CFG.raw_dir / "data"
    if data_dir.exists():
        for p in data_dir.glob("*.tar.gz"):
            year = p.name[: -len(".tar.gz")]
            if year.isdigit():
                out[int(year)] = p
    return out


def iter_records(tar_paths, wanted) -> "list[dict]":
    """Stream tarballs, yielding unified rows for wanted application numbers."""
    rows: list[dict] = []
    for tar_path in tar_paths:
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not (member.isfile() and member.name.endswith(".json")):
                    continue
                app_no = member.name.rsplit("/", 1)[-1][:-5]
                if app_no not in wanted:
                    continue
                row = to_row(json.load(tf.extractfile(member)))
                if row is not None:
                    rows.append(row)
    return rows


def to_row(d: dict) -> dict | None:
    abstract = norm_ws(d.get("abstract", ""))
    if len(abstract) < 50:
        return None
    title = norm_ws(d.get("title", ""))
    claim = first_claim(d.get("claims", ""))
    pub_raw = str(d.get("publication_number") or "")
    pub_clean = pub_raw.split("-")[0]
    index_text = f"{title}. {abstract} {claim}".strip() if claim else f"{title}. {abstract}"
    return {
        "doc_id": f"hupd:{d['application_number']}",
        "source": "hupd",
        "source_type": "patent",
        "title": title,
        "abstract": abstract,
        "first_claim": claim,
        "date": iso_date(d.get("filing_date", "")),
        "labels": str(d.get("main_cpc_label") or ""),
        "url": f"https://patents.google.com/{pub_clean}" if pub_clean else "",
        "ext_id": pub_clean,
        "licence": LICENCE,
        "index_text": index_text,
    }


def build() -> Path:
    wanted, n_candidates = wanted_ids()
    print(f"slice={CFG.slice_name!r} years={CFG.year_range} prefixes={CFG.cpc_prefixes}")
    print(f"metadata candidates (main-label, in years): {n_candidates}")
    print(f"HF_TOKEN: {'set' if hf_token() else 'not set'}")

    rows, parsed_ids, dropped_short = [], set(), 0
    for tar_path in download_year_tars():
        print(f"streaming {tar_path} ({tar_path.stat().st_size/1e9:.2f} GB) ...", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not (member.isfile() and member.name.endswith(".json")):
                    continue
                app_no = member.name.rsplit("/", 1)[-1][:-5]
                if app_no not in wanted:
                    continue
                record = json.load(tf.extractfile(member))
                parsed_ids.add(app_no)
                row = to_row(record)
                if row is None:
                    dropped_short += 1
                else:
                    rows.append(row)
        print(f"  parsed so far: {len(parsed_ids)} ids, {len(rows)} rows", flush=True)

    missing = wanted - parsed_ids
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("doc_id", keep="first")

    n_before_cap = len(df)
    if len(df) > CFG.max_patents:
        keep = df[df["doc_id"].isin(CFG.force_include_ids)]
        rest = df[~df["doc_id"].isin(CFG.force_include_ids)]
        df = pd.concat([keep, rest.sample(CFG.max_patents - len(keep),
                                           random_state=CFG.sample_seed)], ignore_index=True)
    df = df.sort_values("doc_id").reset_index(drop=True)

    CFG.processed_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CFG.patents_parquet, index=False)

    print("\n--- build summary ---")
    print(f"wrote: {CFG.patents_parquet}")
    print(f"candidates={n_candidates} parsed={len(parsed_ids)} missing_from_tar={len(missing)} "
          f"dropped_abstract_lt50={dropped_short}")
    print(f"rows_before_cap={n_before_cap} final_rows={len(df)} cap={CFG.max_patents}")
    print(f"empty_first_claim={int((df['first_claim'] == '').sum())} "
          f"empty_url={int((df['url'] == '').sum())} dup_doc_ids={int(df['doc_id'].duplicated().sum())}")
    main_norm = df["labels"].map(norm_cpc)
    print("per-prefix (first match, config order):",
          {p: int(main_norm.str.startswith(norm_cpc(p)).sum()) for p in CFG.cpc_prefixes})
    print("\n--- 5 sample rows ---")
    for _, r in df.sample(5, random_state=CFG.sample_seed).iterrows():
        print(f"{r['doc_id']} | {r['date']} | {r['labels']} | {r['title'][:70]!r} | "
              f"abstract[{len(r['abstract'])}] claim[:80]={r['first_claim'][:80]!r}")
    assert list(df.columns) == COLUMNS and len(df) > 0 and not df["doc_id"].duplicated().any()
    return CFG.patents_parquet


if __name__ == "__main__":
    build()
