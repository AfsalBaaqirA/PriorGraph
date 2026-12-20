# PriorGraph — Prior-Art Explorer

Enter an invention idea. Get related patents and papers on a timeline — click one for
an AI summary, why it matters to your idea, and a direct link — plus a full
feature-by-feature prior-art report with quote-verified evidence.

Exploration only, not legal advice.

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

## Run

Two terminals (first launch auto-builds the corpus/indexes if missing, one-off ~5 GB):

```powershell
# Terminal 1 — backend (project root, venv active)
uvicorn src.api:app --port 8000

# Terminal 2 — frontend
cd frontend
npm install   # first time only
npm run dev
```

Open http://localhost:5173, type an idea, click **Explore**.

## Tests

```powershell
python -m pytest tests -q
# optional: run the Postgres backend test against a real database
$env:TEST_DATABASE_URL="postgresql://..."; python -m pytest tests/test_db_postgres.py -q
```

## Free deployment (Vercel frontend + HF Space backend + HF bucket + Postgres)

The backend needs Python + PyTorch + a writable data directory, so it runs in a
Hugging Face **Docker Space** (CPU Basic is free), while the React frontend is
served by Vercel. Data lives in a Hugging Face **Storage Bucket** and the database
in a free hosted **Postgres** (e.g. [Neon](https://neon.tech)), so nothing is lost
when the Space restarts.

### 1. Publish the base corpus to an HF Storage Bucket

From your local machine (needs the base data under `data/` and an `HF_TOKEN` with
write access):

```powershell
python scripts/publish_base.py --bucket <user>/priorgraph-data
```

This creates the private bucket if needed and uploads `processed/patents.parquet`,
`index/patents.*` and a `base_manifest.json` (sizes + SHA-256). Generated slices are
added later by the backend itself under `slices/<slice_id>/` in the same bucket.

### 2. Create a free Postgres database

Create a Neon (or Supabase) project, copy the connection string, and set
`DATABASE_URL=postgresql://...` on the backend. Without `DATABASE_URL` the app keeps
using local SQLite (`data/app.db`).

### 3. Deploy the backend Space

Follow [`deploy/hf-space/README.md`](deploy/hf-space/README.md). In short: create a
Docker Space (CPU Basic, free), push the repo with the Space `README.md` metadata,
and set the secrets `HF_DATA_BUCKET`, `HF_TOKEN`, `DATABASE_URL`,
`ALLOWED_ORIGINS`, `OPENROUTER_API_KEY`, `FAST_CHAIN`, `STRONG_CHAIN`.

Persistence options:

- **API sync**: keep `HF_DATA_BUCKET=<user>/priorgraph-data` set. At startup the
  backend pulls the base files if the local disk is empty; completed slices are
  uploaded in the background and fetched on a cache miss before rebuilding.
- **Volume mount**: attach the bucket at `/home/user/app/data` in the Space settings
  and leave `HF_DATA_BUCKET` unset. The app reads/writes the bucket directly.

Only on-demand HUPD year tarballs are ephemeral (re-downloaded when a new slice
needs them).

### 4. Deploy the frontend on Vercel

Import the GitHub repo in Vercel:

- **Root Directory:** `frontend`
- **Framework:** Vite (`npm run build`, output `dist`)
- **Environment variable:** `VITE_API_BASE=https://<user>-<space>.hf.space`

Add your Vercel domain to `ALLOWED_ORIGINS` on the Space (and optionally
`ALLOWED_ORIGIN_REGEX=https://.*\.vercel\.app` for preview deployments). Local dev
needs no env: Vite proxies `/api` and `/health` to `http://localhost:8000`.

## Learn more

- [architecture.md](architecture.md) — full technical design
- `notebooks/01_hupd_metadata_check.ipynb` — dataset exploration behind the slice choice

Licence: MIT (see `LICENSE`). Data sources/licences: see `architecture.md` §15.
