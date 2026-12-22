# PriorGraph — Prior-Art Explorer: Architecture (as built)

**Status:** living document describing the *current* implementation (Vercel
Container deployment, commit `d80d28a` era). It records both the design and the
alternatives that were tried or evaluated along the way (§13 decision log), so
the reasoning isn't lost. Claims marked *(measure)* must come from running the
code/evaluation, never be guessed. Provider limits, model catalogues, and
dataset terms change over time — verify at build time.

---

## 1. What this program is

You type an invention idea in plain language. PriorGraph finds patents and
research papers that overlap with it, compares them **feature by feature**,
surfaces related work you could build on, and points out which of your features
nothing in the corpus covers. It is a **prior-art exploration tool, not a legal
patentability or novelty opinion**, and that disclaimer appears on every report.

### 1.1 Scope (current)

- **Base corpus:** one locked technology slice (medical-imaging patents, 2017,
  ~5,000 applications; §5.1) used as the always-available fallback.
- **Idea-driven slices:** for each new idea the system generates and validates a
  `SliceSpec`, fetches matching HUPD patents + arXiv papers, builds a small
  per-idea index, and caches it in remote storage for reuse (§5.2). This is the
  main search corpus for anything outside the base slice.
- **Free-tier friendly:** local embeddings/reranking (ONNX), LLM calls through
  env-configured provider chains (typically OpenRouter `:free` models).
- **Deployed:** one Vercel Container project serves the React frontend and the
  FastAPI backend from the same origin (§11). No user accounts; ideas are stored
  only as hashes (§10).

### 1.2 Non-goals

- Not legal advice and not a complete prior-art search: findings mean “nothing
  found *in this corpus*”, never “this is novel”.
- Patent coverage is US HUPD filings only (2004–2018 tarballs exist; the base
  corpus is 2017). Non-US and very recent filings are invisible.
- No claim charts, citation/family analysis, multilingual search, or
  scanned-document ingestion.

### 1.3 Design principles

1. **Retrieval first, LLM second.** The LLM only ever reads documents the
   retriever returned. It never “remembers” prior art, so its knowledge cutoff
   cannot invent citations.
2. **The LLM never supplies documents.** Slice specs from the LLM are validated
   and clamped by deterministic code; adapters fetch the actual records
   (§5.2).
3. **Every coverage claim needs a verbatim quote.** A programmatic check must
   find the judge's quote character-for-character (after normalisation) in the
   source text; otherwise the label is downgraded to `not_supported` (§8).
4. **Cache every LLM/API call.** Repeat queries are free, free-tier quotas are
   respected, and results are reproducible (§9, §10).
5. **Small fast model for parsing/judging/summaries, stronger model only for
   the final report prose.** Most calls are cheap; the expensive tier writes
   two short sections.
6. **Code builds the evidence table; the LLM only explains it.** Report
   section 1 is assembled by deterministic code from critic-verified labels, so
   unverified quotes cannot enter the report even if the writer misbehaves.

---

## 2. End-to-end walkthrough

> **User input:** “A wearable patch that measures sweat conductivity during
> exercise, estimates dehydration, and buzzes when the wearer should drink water.”

1. **Parse.** The parser (§7.1) returns an `Idea`: short title/summary, atomic
   features, and several search queries (plain, synonym, patent-style).
2. **Slice routing.** The slice generator proposes a `SliceSpec` (keywords, CPC
   prefixes, arXiv categories, year window, budgets); validation clamps it to
   config caps and intersects patent years with actually-available HUPD
   tarballs (§5.2). If a ready slice matches (locally or in Blob), it is reused;
   otherwise a build starts in the background and this request falls back to
   the base corpus + live arXiv results.
3. **Retrieve.** Queries run through BM25 and dense embeddings on the slice (or
   base) indexes; RRF fuses the lists, a cross-encoder reranks, and a relevance
   gate (`rerank_min_score = -1.0`) hides off-corpus results instead of forcing
   a top-15 (§6).
4. **Timeline (light path).** The UI shows patents/papers on a timeline. Clicking
   a result calls `/api/summary` (global per-document summary cache) and
   `/api/relevance` (per idea-hash + document, quote-verified; §7.4).
5. **Report (full path).** `/api/report` runs parse → retrieve → judge → critic
   → writer (§7.3); the critic downgrades any claim whose quote isn't verbatim.
6. **Persist.** The explore run is stored keyed by a random `run_token` with only
   the idea *hash* (never the text) and an expiry, enabling `?run=` share links
   (§10).

---

## 3. System overview

```mermaid
flowchart LR
    U["Browser (React SPA)"] -->|same origin| API["FastAPI<br/>src/api.py"]
    API --> ORCH["Orchestrator<br/>src/orchestrator.py"]
    API --> ROUTER["Slice router<br/>src/slices/router.py"]
    ROUTER --> GEN["Slice generator + validation<br/>agents/slice_generator.py, slices/validation.py"]
    ROUTER --> ADAPT["Adapters<br/>sources/hupd.py, sources/arxiv.py"]
    API --> RET["Retriever<br/>agents/retriever.py"]
    RET --> EMB["fastembed ONNX<br/>agents/embeddings.py"]
    ORCH --> PARSER["Parser<br/>agents/parser.py"]
    ORCH --> JUDGE["Judge<br/>agents/judge.py"]
    ORCH --> CRITIC["Critic<br/>agents/critic.py"]
    ORCH --> WRITER["Writer<br/>agents/writer.py"]
    subgraph LLMLAYER["src/llm.py"]
        LLM["llm() wrapper<br/>fast / strong tiers, provider fallback + cache"]
        PROV["OpenAI-compatible SDK<br/>OpenRouter / Gemini / Groq / Mistral (env chains)"]
        LLM --> PROV
    end
    PARSER --> LLM
    JUDGE --> LLM
    WRITER --> LLM
    GEN --> LLM
    DB[("Supabase Postgres<br/>or local SQLite<br/>src/db.py")]
    LLM <--> DB
    API <--> DB
    FILES[("Vercel Blob (primary)<br/>or HF Storage Bucket<br/>src/data/hub.py, blobstore.py")]
    API --> FILES
    ROUTER --> FILES
    ADAPT -->|feather + tarballs| FILES
```

---

## 4. Repository layout (current)

```
PriorGraph/
├── README.md                  # run + deploy instructions
├── architecture.md            # this document
├── Dockerfile.vercel          # production container (Vercel Container runtime)
├── frontend/                  # React + Vite SPA (served by the container)
├── src/
│   ├── api.py                 # FastAPI app: endpoints, CORS, static mount
│   ├── config.py              # frozen Cfg: slice, knobs, DATA_ROOT logic
│   ├── schemas.py             # Pydantic contracts between stages
│   ├── llm.py                 # provider chains, caching, summary/relevance
│   ├── db.py                  # dual SQLite/Postgres persistence (§10)
│   ├── orchestrator.py        # full report pipeline (§7.3)
│   ├── agents/
│   │   ├── parser.py          # idea -> features + queries
│   │   ├── slice_generator.py # idea -> SliceSpec proposal (+ fallback)
│   │   ├── embeddings.py      # fastembed embedder/reranker adapters
│   │   ├── retriever.py       # BM25 + NumPy dense + RRF + rerank (§6)
│   │   ├── judge.py           # per-feature overlap labels + quotes
│   │   ├── critic.py          # verbatim verification (§8)
│   │   └── writer.py          # three-section report
│   ├── slices/                # validation, store, router (§5.2)
│   ├── sources/               # adapters: base.py, hupd.py, arxiv.py
│   └── data/
│       ├── hupd.py            # HUPD feather/tarball download + builder
│       ├── hub.py             # remote-storage dispatch (§5.5)
│       └── blobstore.py       # Vercel Blob client (vercel-blob SDK)
├── scripts/publish_base.py    # upload base corpus (+raw data) to Blob/HF
├── deploy/vercel-container/   # deployment notes
├── notebooks/                 # 01_hupd_metadata_check.ipynb (slice counts),
│                              # kaggle_arxiv_build.py (bulk-arXiv experiment)
├── tests/                     # pytest suite (§12)
├── data/                      # git-ignored local/runtime data (DATA_ROOT)
└── requirements.txt
```

`data/` and `archive/` are git-ignored: corpora are rebuildable/re-downloadable
from remote storage or the builders.

---

## 5. Data layer

### 5.1 Base corpus (locked slice)

The original design (§6.1 of the first version of this document) chose **one**
technology slice up front: candidate areas were counted against HUPD's metadata
feather (`notebooks/01_hupd_metadata_check.ipynb`) and **medical imaging**
(CPC `A61B6, A61B5, G01R33, G06T7, G06T11`, filing year **2017**, cap 5,000
patents) was locked into `Cfg` (`slice_name="medical imaging"`,
`corpus_version="v1-medical-2017"`).

Builder (`src/data/hupd.py`): downloads the metadata feather and yearly
tarballs from `HUPD/hupd` (or our remote-storage copies first, §5.5),
**stream-filters** tarballs by application number (never extracts wholesale),
keeps title/abstract/**first claim only** (regex extraction from the single
claims string, test-covered), splits CPC labels, normalises whitespace
(load-bearing for verbatim quotes), and writes `data/processed/patents.parquet`.
Licence discipline: dataset card and metadata disagree on terms; treat the
stricter non-commercial share-alike reading as governing and do not re-host raw
tarballs publicly (§11).

The base corpus is a *fallback*, not the product: it guarantees the timeline
works instantly for medical-imaging-adjacent ideas and while a slice builds.

### 5.2 Idea-driven slices (added after the locked-corpus limitation hurt)

A locked corpus fails any idea outside its slice. The slice system makes the
corpus follow the idea, under strict deterministic control:

1. **Propose** (`agents/slice_generator.py`): an LLM (fast tier) proposes a
   `SliceSpec`; on any failure a deterministic fallback spec is built from the
   idea's keywords. The LLM output is *data*, never documents.
2. **Validate** (`slices/validation.py`): arXiv categories filtered to an
   allowlist; budgets clamped to `slice_max_patents=5_000` /
   `slice_max_papers=2_000`; patent years intersected with HUPD coverage and
   with tarballs actually available (**local ∪ remote-storage years**, cached
   listing); candidate counts computed from the metadata feather. All
   adjustments become warnings on the `ValidatedSlice`.
3. **Fetch** (`src/sources/`): adapters behind a common interface —
   `HupdAdapter` selects application numbers from the feather (main-CPC prefix,
   else title keywords) and streams matching records from year tarballs;
   `ArxivAdapter` pages the arXiv Atom API politely (≥3 s between requests,
   ≤3 pages × 100). Records are deduped and normalised to the unified schema.
4. **Build & store** (`slices/store.py`): writes per-source parquet + indexes
   (BM25 pickle, `*.vectors.npy`, `*.doc_ids.npy`) under
   `data/slices/<slice_id>/`, with `manifest.json` written **last** so a
   half-built slice never looks ready. `slice_id` is a slug + hash of the
   spec's *core* fields (keywords, CPC prefixes, categories, years, countries
   — budgets/name excluded), so equivalent ideas converge on the same slice.
5. **Route** (`slices/router.py`): ready local slice → ready remote slice
   (downloaded from Blob/HF) → background build (current request falls back to
   base corpus + live arXiv, UI polls `/api/slices/{id}/status`). Completed
   slices are uploaded to remote storage in the background.

### 5.3 Papers: bulk dump experiment vs API adapter

A Kaggle arXiv bulk-metadata builder exists (`notebooks/kaggle_arxiv_build.py/.ipynb`)
from evaluating the “build one big papers corpus” approach. It was **not**
adopted as the runtime path: a bulk corpus goes stale, costs disk/time to
maintain, and still needs per-slice filtering. The shipped `ArxivAdapter` asks
the live Atom API per slice — fresh, small, and etiquette-paced. OpenAlex /
Semantic Scholar top-ups and a Google Patents BigQuery slice were evaluated in
the original design and **not implemented** (config endpoints exist only).

### 5.4 Unified corpus schema

Every source writes the same columns (base corpus and each slice):

| Column | Notes |
|---|---|
| `doc_id` | Primary key, e.g. `hupd:<appno>`, `arxiv:<id>` |
| `source`, `source_type` | `hupd`/`arxiv`; `patent`/`paper` |
| `title`, `abstract` | Whitespace-normalised (load-bearing for the critic) |
| `first_claim` | HUPD patents only; empty otherwise |
| `date`, `labels`, `url`, `ext_id`, `licence` | ISO date; main CPC or categories; UI link; publication no./DOI; terms |

Index text is `title. abstract first_claim` (patents) / `title. abstract`
(papers), rebuilt from fields at query time.

### 5.5 Remote file storage (Blob primary, HF bucket fallback)

Container/serverless disks are ephemeral, so files live in object storage
behind one dispatch layer (`src/data/hub.py`, backend chosen by
`STORAGE_BACKEND`, else auto-detect: Vercel Blob credentials → HF bucket):

```
processed/patents.parquet
index/patents.vectors.npy | patents.bm25.pkl | patents.doc_ids.npy
base_manifest.json                     sizes + SHA-256 (verified on pull)
raw/hf/hupd_metadata_2022-02-22.feather
raw/hf/data/YYYY.tar.gz                HUPD year tarballs
slices/<slice_id>/…                    generated slice parquet + indexes
```

- `scripts/publish_base.py` uploads the base corpus once (and, with
  `--years`/`--all-tarballs`, the feather + tarballs). Large uploads use
  multipart on Blob.
- `ensure_base_data()` downloads + checksum-verifies the base files into a
  staging dir, then atomically moves them into place — a partial download
  never looks ready. On Vercel this runs synchronously inside the first
  `/api/status`/retriever call (`ensure_data_ready()`), because background
  threads can't be relied on serverless.
- `ensure_raw_file()` fetches the feather/tarballs on demand (staging → size
  check → atomic move); `bucket_raw_years()` caches the remote year listing
  for 5 minutes so validation can prefer stored tarballs. Anything missing
  falls back to the official `HUPD/hupd` Hub repo.
- `SliceBucket` uploads completed slices (manifest last) and downloads on a
  local miss before any rebuild.

Why Blob over the HF bucket (both implemented): Blob consolidates hosting on
Vercel with OIDC credentials injected per project and a first-party Python SDK;
the HF bucket remains a working fallback (100 GB free private storage, mutable
append without git commits — the reason a *bucket*, not a git-backed Dataset,
was chosen for growing slices). Blob's Hobby allowance (1 GB) is currently the
binding constraint for tarballs (§11).

---

## 6. Indexing and retrieval

### 6.1 No chunking

One index entry per document. Chunking would multiply index size and break
quote provenance (a quote must map back to a whole document field for the
critic). Cost: embedder-side truncation at the model's context limit — BM25
still sees the full `index_text`, complementing dense retrieval.

### 6.2 Lexical: BM25

`BM25Okapi` (`rank_bm25`) over lowercase regex tokens
`[a-z0-9]+(?:[-'][a-z0-9]+)*` with a small English stop-word list, no stemming.

### 6.3 Dense: fastembed (ONNX) + NumPy cosine — FAISS removed

- Embedder: `BAAI/bge-small-en-v1.5` (384-dim) via **fastembed** (ONNX
  Runtime), *not* `sentence-transformers`/PyTorch. Documents are encoded
  normalised with no prefix; queries get the bge instruction prefix
  (`embed_query_prefix`, applied in `dense()`).
- Vectors are stored as plain `*.vectors.npy`; dense search is an exact NumPy
  matmul (`vectors @ query`) over unit vectors — milliseconds at slice scale
  (≤5,000 docs/block).

**Why FAISS was dropped:** the original implementation used
`faiss.IndexFlatIP` + `sentence-transformers`, which dragged in PyTorch
(~1 GB image, seconds of import/CPU per cold start, real RAM pressure at
2 GB). At our block sizes exact matmul is equivalent and simpler; the test
suite's wall time dropped from ~45 s to ~12 s after the switch. Revisit an ANN
index only when a block's measured query latency demands it (§14).

### 6.4 Fusion (RRF) and reranking

Every parser query runs through both retrievers. Per source type, ranked lists
fuse with Reciprocal Rank Fusion (k=60; `n_per_list=50` per list → top
`n_fused_per_type=30`). RRF is scale-free, so BM25's unbounded scores and
cosine similarities merge without calibration. A cross-encoder reranker —
`ms-marco-MiniLM-L-6-v2` via fastembed's ONNX `Xenova/…` weights (config name
`cross-encoder/…` is mapped in `agents/embeddings.py`) — scores
`(idea summary, index_text)` pairs.

Two product rules sit on top of the generic knobs (`n_rerank_per_type=10` in
config is superseded at the API layer):

- The API asks the reranker for `TOP_PER_LANE=15` per lane.
- **Relevance gate** (`rerank_min_score=-1.0`): candidates below the threshold
  are hidden rather than force-filled. The threshold was calibrated on
  in-slice vs off-slice probe queries (relevant docs mostly > −1; off-slice
  tops at −2.3…−8.4, per the config comment). It needs re-checking after the
  ONNX switch (§12) — scores of the same weights differ slightly by runtime.

### 6.5 Live arXiv fallback

While a slice is building, `/api/explore` supplements the base corpus with one
page of live arXiv API results (reranked with the same cross-encoder), so the
timeline is never empty. This is a product fallback, not part of any
(reproducible) evaluation.

---

## 7. Pipeline components and API

### 7.1 Parser (`agents/parser.py`)

Idea → `Idea`: ≤10-word title, 1–3 sentence summary (the reranker's query
side), 3–6 **atomic** features, 6–10 queries spanning plain/synonym/
patent-style wording. Fast tier, strict JSON; on validation failure one repair
retry, then `raw_query()` fallback (raw text as a single query) with a UI
banner. Prompt rule: *use only what the user wrote; never add features.*

### 7.2 Slice generator + validation + router

See §5.2. Key invariant: the LLM proposes a `SliceSpec`; deterministic code
validates/clamps it (`ValidatedSlice` with warnings) and only registered
adapters may fetch documents. Slice identity is
`ValidatedSlice.core_dict()` — budgets and display name are excluded, so
equivalent specs converge on one cached slice.

### 7.3 Report pipeline: judge → critic → writer (`orchestrator.py`)

- **Judge** (`agents/judge.py`): one fast-tier call per document (top
  `n_judge_per_type=5` per source type) labels *each feature*
  `covered`/`partial`/`not_covered`, with a verbatim quote + source field
  required for covered/partial.
- **Critic** (`agents/critic.py`): §8.
- **Writer** (`agents/writer.py`): three sections — (1) feature table built
  **by code** from critic-verified rows only; (2) related work and (3) open
  space written by the **strong tier** from verified evidence exclusively,
  with unknown `[doc_id]` citations stripped post-hoc. The legal disclaimer is
  appended by code, always. Writer failure falls back to a deterministic
  template for sections 2–3; section 1 is unaffected.
- Each stage degrades to partial results with a banner instead of raising.

### 7.4 API surface (`src/api.py`) — the light path vs the report path

| Endpoint | Purpose |
|---|---|
| `GET /health`, `/api/health` | Liveness + `data_ready` + DB `SELECT 1` check when Postgres is configured |
| `GET /api/status` | Corpus readiness; synchronously pulls base data from Blob/HF on a fresh instance |
| `POST /api/explore` | Parse + slice-route + hybrid retrieval → timeline results + shareable `run_token` |
| `POST /api/summary` | Per-document summary; global cache by `(doc_id, prompt_version)`; 20/hour per-client generation cap |
| `POST /api/relevance` | Why a document matters to *this* idea; cached by `(idea_hash, doc_id, prompt_version)`, quotes verified in code before display |
| `POST /api/report` | Full judge/critic/writer pipeline (§7.3) |
| `GET /api/runs/{token}` | Reload a shared run by token (expired runs are purged) |
| `GET /api/slices/{id}/status` | Background slice-build status for polling |

The timeline/light path is what the UI uses interactively; the report path is
the heavier feature-by-feature analysis. Summaries/relevance use the fast tier
with output budgets of 3,000 / 6,000 tokens (`src/llm.py`), escalated
automatically on retry for reasoning models that eat budget on thinking tokens.

### 7.5 Frontend (`frontend/`, React + Vite)

Single-page timeline UI: patents above / papers below a centered axis, zoom +
window pan, click a result for its summary and personal relevance, full report
view, shareable `?run=` links. In production the container serves the built
SPA from the same origin as the API (no CORS, no `VITE_API_BASE`). Locally,
Vite proxies `/api` + `/health` to the backend on :8000. Model names are never
shown in the UI (product rule, not a technical constraint).

---

## 8. The critic — verbatim trust layer

The judge is an LLM: it will sometimes paraphrase, compress, or invent a quote.
The critic is deterministic code that does not believe it.

### 8.1 Normalisation and the substring rule

Quote and candidate title/abstract/first-claim are normalised identically:
Unicode NFKC; curly quotes/dashes → ASCII; lowercase; whitespace runs collapse;
leading/trailing ellipses/punctuation stripped from the quote; an internal
`...` splits the quote and each part (≥ `min_quote_chars=20`) must match, in
order. **No stemming, no stop-word removal** — verbatim means verbatim.

A covered/partial judgement passes iff the normalised quote is a substring of
the normalised named field; found in a *different* field of the same document
it passes but is logged `wrong_field`. `not_covered` needs no quote.

### 8.2 Downgrade rules

| Judge said | Check result | Final label |
|---|---|---|
| covered / partial | quote found verbatim | unchanged (`ok`) |
| covered / partial | missing, too short, or not found | **`not_supported`** — logged with fuzzy score |
| covered / partial | borderline + optional second pass confirms | unchanged; quote **replaced by the real source span** (`rescued_by_llm`) |
| not_covered | — | `not_covered` (`no_quote_needed`) |
| Unknown feature/doc, or feature absent from output | — | dropped/`not_covered`, logged |

`not_supported` rows never enter report section 1 and count as “no coverage”
for open space. The optional LLM second pass (borderline rapidfuzz
`partial_ratio ≥ fuzzy_borderline=85` only) can rescue a label but **never
create a quote**; displayed text is always the genuine span. It is off by
default (`use_llm_second_pass=False`).

### 8.3 Metrics

`quotes_total`, `quotes_failed_raw` (failure rate *before* the critic),
`quotes_rescued_by_llm`, `labels_downgraded_not_supported`, `wrong_field`,
`missing_feature`, per-model fail rates. Quote-fail rate *after* the critic is
0 by construction; any non-zero value is a bug.

---

## 9. LLM layer (`src/llm.py`)

- **Chains from env:** `FAST_CHAIN` (parse, judge, slice spec, summary,
  relevance) and `STRONG_CHAIN` (report prose), each a comma list of
  `provider:model` entries tried in order. All providers go through the
  OpenAI SDK with per-provider `base_url` (OpenRouter's free models are the
  default deployment; Gemini/Groq/Mistral supported the same way). Model
  catalogues churn constantly — chains are configuration, not code, precisely
  so rotations need no redeploy of logic.
- **Wrapper behaviour:** cache lookup → call → extract/validate JSON → one
  repair retry carrying the validation error → store. 429s cool a provider
  down; timeouts/5xx retry once with jitter; everything failing raises
  `LLMUnavailable` and callers degrade (raw-query parse, retrieval-only
  results, template report sections).
- **Caching:** key = `sha256(model + system + user + max_tokens)` in
  `llm_cache`; every attempt is appended to `llm_calls`. Summary/relevance
  have their own document/idea-keyed caches (§10) on top.
- No keys configured ⇒ retrieval-only mode (raw-text queries, no judging).

---

## 10. Persistence, privacy, security

### 10.1 Dual backend (`src/db.py`)

One module, two backends selected by `DATABASE_URL`:

- **Postgres (production):** Supabase via `psycopg` — `prepare_threshold=None`
  for poolers, `?`→`%s` placeholder translation, standard
  `INSERT … ON CONFLICT … DO UPDATE` upserts shared with SQLite. Schema is
  created on first connect; no migration step exists because the app only
  ever writes through these helpers.
- **SQLite (local/tests):** WAL file at `DATA_ROOT/app.db` when no
  `DATABASE_URL` is set. Explicit `path` arguments (tests) always mean SQLite.

Why Postgres at all: on serverless/container hosts a local SQLite file is
per-instance and vanishes on scale-down — share links, caches, and run
history would silently reset. Why keep SQLite: zero-config local dev and
hermetic tests.

Tables: `llm_cache`, `llm_calls`, `api_cache`, `summary_cache`
`(doc_id, model, prompt_version)`, `relevance_cache`
`(idea_hash, doc_id, model, prompt_version)`, `runs`
`(run_token, idea_hash, created_at, expires_at, results_json)`.

### 10.2 Privacy rules (load-bearing, not aspirational)

- **Idea text is never stored.** Runs store `sha256(idea)` only. Relevance is
  keyed by that hash + document, so identical ideas share cached relevance
  without anyone's text persisting. This is a change from the original design,
  which stored full runs locally — rejected once the app became a hosted,
  multi-user service.
- Shareable runs live behind an unguessable `run_token` and **expire**
  (`purge_expired_runs`, default 30 days).
- Summaries are a *global* per-document cache (not per-user): a summary
  generated once serves everyone, which is both cheaper and privacy-neutral.
- Secrets live only in env vars / git-ignored `.env`; prompts are logged only
  at DEBUG. Free-tier providers may log prompts — users are warned not to
  paste a real unpublished invention.

### 10.3 Licensing

Verify current terms at build time and attribute in the README/UI: HUPD
(treat as non-commercial share-alike; cite Suzgun et al.; don't re-host raw
tarballs), arXiv metadata (title/abstract/id, link out), `bge-small-en-v1.5`
and the MiniLM reranker (model-card terms), this codebase MIT (`LICENSE`).

---

## 11. Deployment (Vercel Container)

`Dockerfile.vercel` is the single deployment artifact: a multi-stage build
(Node builds the SPA → slim Python 3.12 stage with `requirements.txt`, the
`src/` tree, `frontend/dist`, and **both ONNX models pre-cached in the image**)
listening on `$PORT` (default 80). One Vercel project, framework preset
**Container** (the `Dockerfile.vercel` filename selects it), root directory =
repo root, no manual build commands.

**Why a container, after trying the alternatives:** the backend was first
deployed as a Vercel *Python Function* (`pyproject.toml` entrypoint +
`vercel.json`). That hit hard platform walls: PyTorch blew the bundle limits,
the filesystem is read-only except 500 MB of `/tmp` (the 943 MB feather alone
doesn't fit), and background build threads freeze/die between requests. The
container runtime lifts the bundle limit (15 GB image), serves the frontend
same-origin (no CORS/`VITE_API_BASE`), and keeps a real server process alive
per instance. HF Docker Spaces was also evaluated (free CPU Basic tier) — it
works with the same image shape, but splits frontend/backend hosting; Vercel
consolidation won. The old Python-function configs were removed, not kept.

Runtime shape and its consequences:

- `DATA_DIR` (default `/home/user/app/data` in-image) is a scratch cache:
  base files and slices are pulled from Blob on miss/instance start
  (`ensure_base_data`), built slices upload back. Nothing durable lives
  locally — by design (§5.5, §10).
- Blob credentials on Vercel come from connecting the store to the project
  (OIDC injected by the platform; the SDK resolves it per call). The app also
  accepts `BLOB_READ_WRITE_TOKEN` (set explicitly on the project; required by
  the local publish script, which runs outside Vercel).
- Hobby limits still bind: 2 GB RAM / 1 vCPU, 300 s per request, scale-to-zero
  after ~5 idle minutes, monthly CPU/memory quotas. Cold starts re-pull local
  data and reload ONNX models — the slim image exists largely to make that
  cheap. New-slice *building* (multi-GB tarballs, minutes of embedding) does
  not reliably fit; pre-built slices do. Full builds belong on a
  disk-backed host running the same image.
- Free Supabase projects pause after a week idle — ping `/health` daily.

Local development mirrors production two ways: uvicorn + Vite dev server
(hot reload), or `docker build -f Dockerfile.vercel` + `docker run`
(the exact deployed artifact). See `README.md`.

---

## 12. Evaluation and testing — current state (honest)

- **Unit/integration tests exist and are the regression net:** `tests/` covers
  RRF fusion, rerank gating, NumPy-vector dense search, parser, judge/critic
  (verbatim rules, paraphrase must fail), writer/orchestrator with fakes,
  slices (validation, store, router with fake adapters), hub/Blob storage
  (fake clients), DB (SQLite always; Postgres only when `TEST_DATABASE_URL`
  is set), LLM wrapper (stubbed providers), and deployment config. 63 passed,
  1 skipped at last full run.
- **Retrieval smoke:** `python -m src.agents.retriever search "<query>"`
  prints reranked top-10 — manual checks only.
- **Formal evaluation harness: not built yet.** The original design (§13 of
  v1: ~30 hand-written gold ideas, Recall@10/MRR grid, grounding hand-check)
  remains the plan, not a shipped artefact — there is no `eval/` directory.
  Until it exists, quality numbers (including the `-1.0` rerank gate, calibrated
  on ad-hoc probes) should be treated as provisional. Building it is the top
  open item (§14).

---

## 13. Decision log — approaches tried or evaluated

“Tried” = implemented and run in this repo; “evaluated” = analysed with
docs/limits and rejected or deferred. Nothing here is claimed measured unless
noted.

| Decision | Tried / evaluated | Outcome and reason |
|---|---|---|
| UI: one-page Streamlit monolith → React SPA + FastAPI | Streamlit was the original design; React+FastAPI shipped | Interactive timeline, same-origin deployment, and a real API for share links outweigh Streamlit's single-process simplicity |
| One locked corpus slice | Shipped first (medical imaging, §5.1) | Fails every out-of-slice idea → kept as base/fallback only |
| Idea-driven slices | Implemented (`src/slices/`) | Corpus follows the idea under deterministic validation; LLM never supplies documents |
| Papers via Kaggle bulk dump | Notebook builder tried (`notebooks/kaggle_arxiv_build.py`) | Not adopted: stale/heavy bulk corpus vs fresh per-slice Atom API at slice scale |
| Dense stack: `sentence-transformers` + FAISS | Implemented originally | Replaced: PyTorch image/import/RAM cost at 2 GB container limits; exact NumPy cosine is equivalent at ≤5k docs/block (suite 45 s → 12 s) |
| BM25-only / dense-only retrieval | Evaluated (+ ablation grid planned) | Hybrid chosen: exact vocabulary + paraphrase recall; RRF avoids score calibration |
| Document chunking | Evaluated | Rejected: breaks quote-to-field provenance the critic depends on |
| Reranker model size (MiniLM vs bge-reranker-base) | MiniLM shipped; base evaluated on paper | MiniLM via ONNX is ~free at our list sizes (≤30/type); revisit only if hand-checks show ranking errors |
| Relevance gate at −1.0 | Calibrated on in/out-of-slice probes; implemented | Prevents forced irrelevant top-15s. Needs re-probe after ONNX switch (§12) |
| SQLite only | Shipped originally | Replaced in production: per-instance files break share links/caches serverless → dual backend, SQLite kept for local/tests |
| File storage: HF **Dataset** (git) → HF **Bucket** → Vercel Blob | Dataset considered; bucket implemented; Blob implemented (primary) | Mutable append without git commits (bucket); then platform consolidation + OIDC + Python SDK (Blob). HF bucket kept as fallback. Blob Hobby quota (1 GB) currently blocks tarball hosting |
| Vercel Python Functions | Deployed, then replaced | 500 MB bundle vs PyTorch, read-only FS vs 943 MB feather, frozen background threads |
| HF Docker Spaces | Evaluated (free CPU Basic) | Viable generic-Docker option; not chosen — splits hosting, Vercel container consolidates frontend+backend+storage auth |
| Single LLM provider / fixed models | Evaluated | Env-configured multi-provider chains: free-model churn and 429s are absorbed by fallback, no code redeploy |
| Hosted embeddings/vector DBs (APIs, Qdrant, pgvector…) | Evaluated on paper | Rejected at current scale: local ONNX + in-process NumPy is simpler, private, and free; revisit if corpus ≫100k docs |
| HNSW/IVF indices, `bm25s`/FTS5 | Evaluated (§14) | Deferred until measured latency/memory at larger scale demands them |

---

## 14. Limitations and open decisions

- **No formal eval harness yet** (§12) — the biggest known gap. Build the
  gold-idea retrieval + grounding evaluation before trusting threshold tuning.
- **Rerank gate recalibration** after the torch→ONNX switch (same weights,
  slightly different scores).
- **`max_seq_length`** in `Cfg` is retained from the sentence-transformers era
  but no longer wired into the fastembed adapter (model-native truncation
  applies) — either wire it or remove it.
- **Slice building on Vercel** is unreliable for tarball-sized inputs
  (300 s / ephemeral disk); pre-built slices are fine. Decide: Pro limits,
  a disk-backed builder host, or accept rebuild-on-miss.
- **Blob quota:** tarballs/feather (≈5.8 GB) exceed Hobby Blob; either Pro
  (usage-based, cheap) or keep raw data in the HF bucket (100 GB free) and
  Blob for parquets/slices only.
- **Scaling triggers (§16 of v1, still valid in spirit):** if a block grows
  past ~200k vectors, reintroduce an ANN index (FAISS HNSW) and re-measure
  recall vs exact; if BM25 RAM hurts, swap `rank_bm25` → `bm25s`/FTS5 behind
  the same tokeniser interface. Corpus growth is a rebuild + republish, never
  in-place mutation.
- **Judge band fuzziness:** `partial` is genuinely borderline; the hand-check
  agreement number (once eval exists) is the honest measure.
- Semantic Scholar/OpenAlex top-ups and Google Patents remain unimplemented
  options behind the adapter interface.
