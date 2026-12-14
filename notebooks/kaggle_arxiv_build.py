# %% [markdown]
# # PriorGraph — arXiv global corpus build (Kaggle)
#
# Converts the Kaggle arXiv metadata snapshot (5.8 GB JSONL) into:
# - partitioned Parquet shards (unified PriorGraph schema)
# - `bge-small-en-v1.5` embedding shards (float16, GPU)
# - BM25S sparse indexes per shard
# - a FAISS IVF-PQ index + SQLite metadata sidecar + manifest
#
# **Pilot first:** `LIMIT_RECORDS = 100_000` in the setup cell. After a clean
# pilot, set it to `None` and re-run all cells — completed shards are reused.
# Each stage is resumable: existing shard outputs are skipped on re-run.

# %%
"""PriorGraph Kaggle arXiv build: convert -> embed -> BM25S -> FAISS -> package."""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# ----------------------------- CONFIG (edit here) -----------------------------
LIMIT_RECORDS = 100_000          # PILOT; set None for the FULL arXiv snapshot
SHARD_SIZE = 50_000              # accepted records per parquet/embedding/BM25 shard
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
MAX_SEQ_LENGTH = 256
FAISS_NLIST_CAP = 4096
FAISS_PQ_M = 48                  # 384 dims / 8 dims per subquantizer
FAISS_NPROBE = 32
FAISS_TRAIN_SAMPLE = 200_000
INCLUDE_EMBEDDINGS_IN_ZIP = False
SEED = 42

OUT_ROOT = Path("/kaggle/working/arxiv_global") if Path("/kaggle/working").exists() else Path("arxiv_global_output")
PARQUET_DIR = OUT_ROOT / "parquet_shards"
EMB_DIR = OUT_ROOT / "embeddings"
BM25_DIR = OUT_ROOT / "bm25s_shards"
META_DB = OUT_ROOT / "paper_meta.sqlite"
FAISS_PATH = OUT_ROOT / "papers.faiss"
MANIFEST_PATH = OUT_ROOT / "manifest.json"
ZIP_PATH = Path("/kaggle/working/arxiv_global_artifacts.zip") if Path("/kaggle/working").exists() else Path("arxiv_global_artifacts.zip")

COLUMNS = ["doc_id", "source", "source_type", "title", "abstract", "first_claim",
           "date", "labels", "url", "ext_id", "licence", "index_text"]
SCHEMA = pa.schema([(c, pa.string()) for c in COLUMNS])
LICENCE = "arXiv metadata (CC0 via Kaggle mirror); paper licence per arXiv page"


def log(*args):
    print(f"[{datetime.now().strftime('%H:%M:%S')}]", *args, flush=True)


def find_input() -> Path:
    name = "arxiv-metadata-oai-snapshot.json"
    for root in (Path("/kaggle/input"), Path("../input"), Path("input")):
        if root.exists():
            hits = sorted(root.rglob(name), key=lambda p: p.stat().st_size, reverse=True)
            if hits:
                return hits[0]
    hit = Path(name)
    if hit.exists():
        return hit
    raise FileNotFoundError(f"{name} not found under /kaggle/input — attach the arXiv dataset")


def ensure_dirs():
    for d in (OUT_ROOT, PARQUET_DIR, EMB_DIR, BM25_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _manifest_load() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_manifest(updates: dict) -> dict:
    ensure_dirs()
    m = _manifest_load()
    m.update(updates)
    m["updated_at"] = datetime.now(timezone.utc).isoformat()
    m.setdefault("corpus_version", "papers-arxiv-global-v1")
    m.setdefault("config", {
        "limit_records": LIMIT_RECORDS, "shard_size": SHARD_SIZE,
        "embed_model": EMBED_MODEL, "max_seq_length": MAX_SEQ_LENGTH,
        "faiss": {"type": "IVFPQ", "nlist_cap": FAISS_NLIST_CAP, "pq_m": FAISS_PQ_M,
                  "nprobe": FAISS_NPROBE, "train_sample": FAISS_TRAIN_SAMPLE},
    })
    tmp = MANIFEST_PATH.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)
    return m


def shard_files() -> list[Path]:
    return sorted(PARQUET_DIR.glob("shard_*.parquet")) if PARQUET_DIR.exists() else []


def parquet_rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def ensure_package(import_name: str, pip_name: str):
    try:
        return __import__(import_name)
    except ImportError:
        log(f"installing {pip_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
        return __import__(import_name)


# %%
# ----------------------------- Stage 1: convert -----------------------------
def _norm_ws(text) -> str:
    return " ".join(str(text or "").split())


def _clean_doi(doi) -> str:
    doi = str(doi or "").strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.lower().startswith(prefix):
            doi = doi[len(prefix):]
            break
    return doi.strip().lower()


def _date_from_record(rec: dict, base_id: str) -> str:
    versions = rec.get("versions") or []
    if versions:
        created = str(versions[0].get("created") or "")[:10]
        if re.match(r"^\d{4}-\d{2}-\d{2}$", created):
            return created
    m = re.match(r"^(\d{2})(\d{2})\.\d{4,5}$", base_id)  # new-style YYMM.NNNN
    if m:
        yy, mm = int(m.group(1)), int(m.group(2))
        year = 1900 + yy if yy >= 91 else 2000 + yy
        return f"{year:04d}-{mm:02d}-01"
    return ""


def record_to_row(rec: dict):
    base_id = re.sub(r"v\d+$", "", str(rec.get("id") or "").strip())
    title = _norm_ws(rec.get("title"))
    abstract = _norm_ws(rec.get("abstract"))
    if not base_id or not title or len(abstract) < 50:
        return None
    doi = _clean_doi(rec.get("doi"))
    return {
        "doc_id": f"arxiv:{base_id}",
        "source": "arxiv",
        "source_type": "paper",
        "title": title,
        "abstract": abstract,
        "first_claim": "",
        "date": _date_from_record(rec, base_id),
        "labels": _norm_ws(rec.get("categories")),
        "url": f"https://arxiv.org/abs/{base_id}",
        "ext_id": doi or base_id,
        "licence": LICENCE,
        "index_text": f"{title}. {abstract}",
    }


def _meta_conn() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(str(META_DB))
    conn.execute(
        "CREATE TABLE IF NOT EXISTS papers (doc_id TEXT PRIMARY KEY, title TEXT, "
        "abstract TEXT, first_claim TEXT, date TEXT, labels TEXT, url TEXT, "
        "source TEXT, ext_id TEXT, licence TEXT)")
    conn.commit()
    return conn


def convert_stage(limit=LIMIT_RECORDS):
    inp = find_input()
    ensure_dirs()
    existing = shard_files()
    skip_cum = sum(parquet_rows(p) for p in existing)
    next_shard = len(existing)
    log(f"input={inp} ({inp.stat().st_size/1e9:.2f} GB) existing_shards={len(existing)} "
        f"existing_rows={skip_cum} limit={limit}")
    conn = _meta_conn()
    seen = accepted = skipped_bad = 0
    batch: list[dict] = []

    def flush(rows, idx):
        if not rows:
            return
        path = PARQUET_DIR / f"shard_{idx:05d}.parquet"
        if not path.exists():
            tmp = path.with_suffix(".tmp.parquet")
            pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp,
                           compression="zstd", compression_level=3)
            tmp.replace(path)
        conn.executemany(
            "INSERT OR REPLACE INTO papers (doc_id,title,abstract,first_claim,date,labels,url,source,ext_id,licence) "
            "VALUES (:doc_id,:title,:abstract,:first_claim,:date,:labels,:url,:source,:ext_id,:licence)", rows)
        conn.commit()
        log(f"  shard {idx}: {len(rows)} rows -> {path.name} (accepted={accepted})")

    t0 = time.time()
    with open(inp, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if limit is not None and accepted >= limit:
                break
            seen += 1
            try:
                rec = json.loads(line)
            except Exception:
                skipped_bad += 1
                continue
            row = record_to_row(rec)
            if row is None:
                skipped_bad += 1
                continue
            if accepted < skip_cum:      # already in an existing shard: stream past it
                accepted += 1
                continue
            batch.append(row)
            accepted += 1
            if len(batch) == SHARD_SIZE:
                flush(batch, next_shard)
                next_shard += 1
                batch = []
            if seen % 200_000 == 0:
                log(f"  seen={seen} accepted={accepted} skipped={skipped_bad} "
                    f"elapsed={time.time()-t0:.0f}s")
    if batch:
        flush(batch, next_shard)
    conn.close()
    shards = [{"file": p.name, "rows": parquet_rows(p)} for p in shard_files()]
    save_manifest({"stage_convert": {"input": str(inp), "seen": seen, "accepted": accepted,
                                     "skipped_bad": skipped_bad, "limit": limit, "shards": shards}})
    log(f"CONVERT done: accepted={accepted} in {len(shards)} shards ({time.time()-t0:.0f}s)")
    return shards


# %%
# ----------------------------- Stage 2: embed -----------------------------
def embed_stage():
    import torch
    from sentence_transformers import SentenceTransformer

    ensure_dirs()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}")
    model = SentenceTransformer(EMBED_MODEL, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH
    batch_size = 256 if device == "cuda" else 32
    total = dim = 0
    for shard in shard_files():
        stem = shard.stem
        emb_path, ids_path = EMB_DIR / f"{stem}.npy", EMB_DIR / f"{stem}.doc_ids.npy"
        rows = pq.read_table(shard, columns=["doc_id", "index_text"]).to_pylist()
        if emb_path.exists() and ids_path.exists():
            shape = np.load(emb_path, mmap_mode="r").shape
            if shape == (len(rows), 384):
                log(f"embed {stem}: exists {shape}, skip")
                total += len(rows); dim = int(shape[1]); continue
        t0 = time.time()
        vecs = model.encode([r["index_text"] for r in rows], batch_size=batch_size,
                            normalize_embeddings=True, show_progress_bar=False,
                            convert_to_numpy=True).astype(np.float16)
        tmp = emb_path.with_suffix(".tmp.npy")
        np.save(tmp, vecs); tmp.replace(emb_path)
        tmp_ids = ids_path.with_suffix(".tmp.npy")
        np.save(tmp_ids, np.array([r["doc_id"] for r in rows], dtype=str)); tmp_ids.replace(ids_path)
        total += len(rows); dim = int(vecs.shape[1])
        log(f"embed {stem}: {len(rows)} rows in {time.time()-t0:.0f}s (total={total})")
    save_manifest({"stage_embed": {"model": EMBED_MODEL, "device": device,
                                   "total_vectors": total, "dim": dim}})
    log(f"EMBED done: {total} vectors dim={dim}")
    return total


# %%
# ----------------------------- Stage 3: BM25S -----------------------------
def bm25_stage():
    bm25s = ensure_package("bm25s", "bm25s")
    ensure_dirs()
    done = []
    for shard in shard_files():
        dest = BM25_DIR / shard.stem
        marker = dest / "_SUCCESS.json"
        if marker.exists():
            log(f"bm25 {shard.stem}: exists, skip")
            done.append(shard.stem); continue
        texts = pq.read_table(shard, columns=["index_text"]).column("index_text").to_pylist()
        t0 = time.time()
        tokens = bm25s.tokenize(texts, stopwords="en")
        retriever = bm25s.BM25()
        retriever.index(tokens)
        dest.mkdir(parents=True, exist_ok=True)
        retriever.save(str(dest))
        marker.write_text(json.dumps({"shard": shard.stem, "rows": len(texts)}), encoding="utf-8")
        done.append(shard.stem)
        log(f"bm25 {shard.stem}: {len(texts)} docs in {time.time()-t0:.0f}s")
    save_manifest({"stage_bm25s": {"backend": "bm25s", "shards": done}})
    log(f"BM25 done: {len(done)} shard indexes")
    return done


# %%
# ----------------------------- Stage 4: FAISS -----------------------------
def faiss_stage():
    faiss = ensure_package("faiss", "faiss-cpu")
    ensure_dirs()
    total = sum(parquet_rows(p) for p in shard_files())
    man = _manifest_load()
    prev = (man.get("stage_faiss") or {})
    if FAISS_PATH.exists() and prev.get("rows") == total and prev.get("total") == total:
        log(f"faiss: exists for {total} rows, skip")
        return prev
    # Deterministic evenly-spaced training sample across embedding shards.
    emb_files = sorted(EMB_DIR.glob("shard_*.npy"))
    emb_files = [p for p in emb_files if not p.name.endswith(".doc_ids.npy")]
    if not emb_files:
        raise RuntimeError("no embedding shards found — run embed stage first")
    per_shard = max(1, FAISS_TRAIN_SAMPLE // len(emb_files))
    sample_parts = []
    for p in emb_files:
        arr = np.load(p, mmap_mode="r")
        take = min(per_shard, arr.shape[0])
        idx = np.linspace(0, arr.shape[0] - 1, take).astype(int)
        sample_parts.append(np.asarray(arr[idx], dtype=np.float32))
    sample = np.ascontiguousarray(np.vstack(sample_parts))
    dim = int(sample.shape[1])
    nlist = int(round((4 * np.sqrt(total)) / 1024.0) * 1024)
    nlist = max(64, min(FAISS_NLIST_CAP, nlist, max(64, len(sample) // 50)))
    log(f"faiss IVF-PQ train: total={total} sample={len(sample)} dim={dim} nlist={nlist} m={FAISS_PQ_M}")
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(quantizer, dim, nlist, FAISS_PQ_M, 8)
    index.nprobe = FAISS_NPROBE
    t0 = time.time()
    index.train(sample)
    for p in emb_files:
        arr = np.load(p)
        index.add(np.ascontiguousarray(arr.astype(np.float32)))
        log(f"  added {p.name} (ntotal={index.ntotal})")
    tmp = FAISS_PATH.with_suffix(".tmp.faiss")
    faiss.write_index(index, str(tmp)); tmp.replace(FAISS_PATH)
    info = {"type": "IndexIVFPQ", "metric": "IP(cosine)", "rows": total, "total": total,
            "dim": dim, "nlist": nlist, "pq_m": FAISS_PQ_M, "nprobe": FAISS_NPROBE,
            "train_seconds": round(time.time() - t0, 1)}
    save_manifest({"stage_faiss": info})
    log(f"FAISS done: {info}")
    return info


# %%
# ----------------------------- Stage 5: validate + package -----------------------------
def _sha256_ids(ids) -> str:
    h = hashlib.sha256()
    for x in ids:
        h.update(str(x).encode()); h.update(b"\n")
    return h.hexdigest()


def package_stage():
    ensure_dirs()
    faiss = ensure_package("faiss", "faiss-cpu")
    shards = shard_files()
    total = sum(parquet_rows(p) for p in shards)
    meta_count = 0
    conn = sqlite3.connect(str(META_DB))
    try:
        meta_count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    finally:
        conn.close()
    index = faiss.read_index(str(FAISS_PATH))
    h = hashlib.sha256()
    all_ids = []
    for p in shards:
        ids = pq.read_table(p, columns=["doc_id"]).column("doc_id").to_pylist()
        all_ids.extend(ids)
        for x in ids:
            h.update(x.encode()); h.update(b"\n")
    np.save(OUT_ROOT / "papers.doc_ids.npy", np.array(all_ids, dtype=str))
    bm25_done = len(list(BM25_DIR.glob("*/_SUCCESS.json")))
    checks = {"parquet_rows": total, "doc_ids": len(all_ids), "meta_rows": meta_count,
              "faiss_ntotal": int(index.ntotal), "bm25_shards": bm25_done,
              "parquet_shards": len(shards), "doc_ids_sha256": h.hexdigest()}
    ok = (checks["parquet_rows"] == checks["doc_ids"] == checks["meta_rows"]
          == checks["faiss_ntotal"] and bm25_done == len(shards))
    save_manifest({"stage_package": {"checks": checks, "valid": bool(ok)}})
    log(f"VALIDATION {'PASS' if ok else 'FAIL'}: {checks}")
    if not ok:
        raise RuntimeError(f"validation failed: {checks}")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    t0 = time.time()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in shards:
            zf.write(p, f"parquet_shards/{p.name}")
        zf.write(META_DB, "paper_meta.sqlite")
        zf.write(FAISS_PATH, "papers.faiss")
        zf.write(OUT_ROOT / "papers.doc_ids.npy", "papers.doc_ids.npy")
        zf.write(MANIFEST_PATH, "manifest.json")
        for marker in sorted(BM25_DIR.glob("*/_SUCCESS.json")):
            shard_dir = marker.parent
            for f in sorted(shard_dir.rglob("*")):
                if f.is_file():
                    zf.write(f, f"bm25s_shards/{shard_dir.name}/{f.relative_to(shard_dir)}")
        if INCLUDE_EMBEDDINGS_IN_ZIP:
            for p in sorted(EMB_DIR.glob("*.npy")):
                zf.write(p, f"embeddings/{p.name}")
    log(f"ZIP done: {ZIP_PATH} ({ZIP_PATH.stat().st_size/1e9:.2f} GB) in {time.time()-t0:.0f}s")
    log("Download arxiv_global_artifacts.zip from this notebook's Output, then integrate locally.")
    return checks


def main():
    convert_stage()
    embed_stage()
    bm25_stage()
    faiss_stage()
    package_stage()


if __name__ == "__main__":
    main()
