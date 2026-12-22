# PriorGraph — Prior-Art Explorer

Enter an invention idea. Get related patents and papers on a timeline — click one for
an AI summary, why it matters to your idea, and a direct link — plus a full
feature-by-feature prior-art report with quote-verified evidence.

Exploration only, not legal advice.

## Architecture

```
Browser
  └─ Vercel Container (Dockerfile.vercel)          ← one deployment
       ├─ React frontend (frontend/dist, served at /)
       └─ FastAPI backend (src/api.py, same origin — no CORS)
            ├─ Idea parsing (LLM fast chain, raw-query fallback)
            ├─ Slice router: LLM proposes a SliceSpec; code validates/clamps
            │    it, then adapters fetch real documents — HUPD patents
            │    (metadata feather + year tarballs) and arXiv papers —
            │    into a per-idea slice (parquet + BM25/vectors indexes)
            ├─ Retrieval: BM25 + dense embeddings fused with RRF, then
            │    cross-encoder rerank (fastembed/ONNX: bge-small-en-v1.5,
            │    MiniLM-L-6 — no PyTorch/FAISS at runtime)
            └─ Timeline results → per-document AI summary (cached globally
                 per document) and idea-relevance analysis (cached per
                 idea-hash + document, quote-verified)
```

Persistent state lives outside the (ephemeral) container:

- **Database — Supabase Postgres** (`DATABASE_URL`): runs/share links, summary,
  relevance and LLM caches. Idea text is stored only as a SHA-256 hash; runs
  expire and are purged. Locally without `DATABASE_URL` it falls back to
  SQLite (`data/app.db`).
- **Files — Vercel Blob** (`STORAGE_BACKEND=vercel-blob`, HF bucket as
  fallback): base corpus (`processed/patents.parquet`, `index/patents.*`),
  HUPD raw data (`raw/hf/…feather`, `raw/hf/data/*.tar.gz`), and generated
  slices (`slices/<slice_id>/…`). The backend pulls what's missing into
  `DATA_DIR` and uploads newly built slices back; identical ideas reuse the
  same slice instead of rebuilding.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## API key and free model

Copy `.env.example` to `.env` and fill in your keys:

```dotenv
HF_TOKEN=hf_...                  # Hugging Face token (read for data bucket; write for publishing)
OPENROUTER_API_KEY=sk-or-...     # OpenRouter key — powers the AI features
FAST_CHAIN=openrouter:google/gemma-4-31b-it:free,openrouter:meta/muse-ember-1.1:free,openrouter:nvidia/nemotron-3.5-lightning:free
```

Pick any current `:free` model from openrouter.ai/models (filter "Free") and put it
after `openrouter:` in `FAST_CHAIN`. Listing 2–3 works as fallbacks. Without a key the
timeline/retrieval still run; AI summaries and parsing fall back gracefully.

## Run locally

Two terminals — dev mode with hot-reload frontend:

```powershell
# Terminal 1 — backend (project root, venv active)
uvicorn src.api:app --port 8000

# Terminal 2 — frontend (Vite proxies /api + /health to :8000)
cd frontend
npm install   # first time only
npm run dev
```

Open http://localhost:5173, type an idea, click **Explore**.

First launch needs the base corpus + indexes under `data/` (git-ignored). If
`HF_DATA_BUCKET` or Vercel Blob credentials are set in `.env`, they're pulled
from remote storage automatically; otherwise the backend builds them locally
(one-off ~5 GB download: HUPD metadata feather + 2017 tarball).

Or run the exact production image locally (frontend + backend, one port):

```powershell
docker build -f Dockerfile.vercel -t priorgraph .
docker run --env-file .env -p 8080:80 priorgraph
# open http://localhost:8080
```

## Tests

```powershell
python -m pytest tests -q
# optional: run the Postgres backend test against a real database
$env:TEST_DATABASE_URL="postgresql://..."; python -m pytest tests/test_db_postgres.py -q
```


## Deploy on Vercel (container)

The whole app runs as one Vercel **Container** project built from
`Dockerfile.vercel` — it serves the frontend and the API from the same origin,
so there is no separate frontend deployment and no `VITE_API_BASE` to set.
State persists in Supabase (database) and Vercel Blob (files), not in the
container.

### 1. Publish the base data to Blob (once, from your machine)

```powershell
python -m src.agents.retriever build   # writes index/patents.vectors.npy etc.
python scripts/publish_base.py --storage blob
```

This uploads the ~19 MB base corpus + indexes. Add `--years 2017` /
`--all-tarballs` only on a paid Blob plan (feather + tarballs ≈ 5.8 GB; the
free Hobby allowance is 1 GB).

### 2. Create the project and connect storage

- Vercel → New Project → import this repo. Framework preset: **Container**
  (auto-detected from `Dockerfile.vercel`); Root Directory = repo root. Leave
  build/install/output commands at their defaults — the Dockerfile build does
  everything.
- Storage → Create **Blob** store (**Private**) and connect it to this project
  (Production, optionally Preview). Keep the env prefix `BLOB`.
- Set env vars:

  | Name | Value |
  | --- | --- |
  | `DATABASE_URL` | Supabase session-pooler connection string |
  | `STORAGE_BACKEND` | `vercel-blob` |
  | `BLOB_READ_WRITE_TOKEN` | from the store connection (also enable “add a read-write token env var” when connecting) |
  | `OPENROUTER_API_KEY`, `FAST_CHAIN`, `STRONG_CHAIN` | LLM keys/models |
  | `HF_TOKEN` | optional (official HUPD fallback / HF-bucket mode) |

### 3. Verify

- `GET /health` → `{"ok": true, "database": true}`
- `GET /api/status` → `{"ready": true}` — first call pulls the base corpus
  from Blob into the container (allow up to a minute)
- Open `/` and run an exploration.

### Limits to know

Hobby container limits apply: 2 GB RAM, 300 s per request, scale-to-zero after
~5 idle minutes, monthly CPU/memory quotas. Pre-built slices load from Blob
inside those limits; *building* a brand-new slice needs multi-GB tarballs and
belongs on a disk-backed container host (same `Dockerfile.vercel` image).
Free Supabase projects pause after a week of inactivity — ping `/health`
daily (e.g. UptimeRobot) to keep it awake.

## Learn more

- [architecture.md](architecture.md) — full technical design
- `notebooks/01_hupd_metadata_check.ipynb` — dataset exploration behind the slice choice

Licence: MIT (see `LICENSE`). Data sources/licences: see `architecture.md` §15.
