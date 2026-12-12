# PriorGraph — Prior-Art Explorer

Type an invention idea in plain language; get overlapping patents and papers compared
**feature by feature**, with every coverage claim backed by a verbatim quote verified
against the source text. Timeline first: related patents and papers plotted by date,
click a bubble for a cached AI summary, a quote-checked relevance note for *your*
idea, and a direct link to the source. Then a full 3-section report: possible overlaps
(evidence table), related work to build on, and open space.

**Exploration only — not legal advice, not a patentability or novelty opinion.**
No coverage found means none found *in this corpus*.

Full technical design: **[architecture.md](architecture.md)**.

## Current status

Implemented and runnable:

- HUPD patent corpus builder (medical-imaging slice, 2017 US applications, capped 5,000)
- Hybrid retrieval: BM25 + `bge-small` embeddings/FAISS, RRF fusion, cross-encoder rerank
- Streamlit timeline UI (top-15 patents + top-15 live arXiv papers), on-click AI
  summaries (globally cached) and personal relevance notes (quote-verified)
- Idea parser, overlap judge, verbatim critic, report writer, orchestrator pipeline
- SQLite cache layer (WAL): LLM cache, per-document summary cache, per-idea relevance
  cache, hashed-idea runs with shareable `?run=` links

Not yet: offline papers corpus (papers currently come from live arXiv search in the
timeline; the local papers index plugs in automatically once `papers.parquet` exists),
evaluation results (no numbers are claimed until the eval harness produces them).

## Prerequisites

- **Python 3.10+** (developed on 3.10 / Windows; macOS/Linux commands noted where they differ)
- ~6 GB free disk for the first corpus build (raw tarballs live in git-ignored `data/`)
- **Hugging Face token (read-only)** — optional but recommended: the dataset/models are
  public, a token just raises download rate limits. Create at huggingface.co/settings/tokens.
- **OpenRouter API key** — required only for AI features (parsing, judging, summaries,
  relevance, report prose). Retrieval/timeline browsing works without it (graceful
  fallback). Create at openrouter.ai/keys.

## Setup

```powershell
# 1. Clone and enter the project
git clone https://github.com/AfsalBaaqirA/PriorGraph.git
cd PriorGraph

# 2. Virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
# (PowerShell execution-policy block? then first, in this shell only:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass)

# 3. CPU-only torch FIRST (keeps the Windows install light), then the rest
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 4. Verify the stack imports
python -c "import faiss, sentence_transformers, rank_bm25, streamlit, openai; print('ok')"
```

Optional, for the exploration notebook (`notebooks/01_hupd_metadata_check.ipynb`):

```powershell
python -m ipykernel install --user --name priorgraph --display-name "Python (PriorGraph)"
```

(If you open the folder in VS Code, `.vscode/settings.json` may already point at
`.venv` — select the **Python (PriorGraph)** kernel for notebooks.)

## Configure `.env`

```powershell
Copy-Item .env.example .env     # then edit .env — it is git-ignored, never commit it
```

Fill in:

```dotenv
HF_TOKEN=hf_...                          # Hugging Face read-only token
OPENROUTER_API_KEY=sk-or-...             # OpenRouter key
FAST_CHAIN=openrouter:google/gemma-4-31b-it:free,openrouter:meta/muse-ember-1.1:free,openrouter:nvidia/nemotron-3.5-lightning:free
STRONG_CHAIN=openrouter:<stronger-model>:free   # optional; writer falls back to FAST_CHAIN
```

- Model IDs change often: pick current `:free` models at openrouter.ai/models
  (filter "Free"). The chain falls through to the next model on 429s/errors, so
  listing 2–3 free models is more reliable than one.
- The OpenAI SDK is used only as a generic OpenAI-compatible client pointing at
  OpenRouter (`base_url`) — no OpenAI account/billing is involved. It also serves
  stronger/deeper models later via `STRONG_CHAIN`.
- Leave keys blank to run retrieval-only (parser falls back to raw-text search,
  summaries show as unavailable). Unaffected: timeline, abstracts, links.

> **Privacy:** don't paste a real unpublished invention into any tool backed by
> free LLM tiers — providers may log/train on inputs (check each provider's terms).
> PriorGraph stores only a SHA-256 hash of your idea, never the raw text.

## Build the patent corpus (first run only)

Downloads the HUPD metadata feather (~988 MB, once) and the 2017 tarball (~4.67 GB),
streams it (never extracts), filters to the locked medical-imaging slice
(main-CPC prefixes `A61B6, A61B5, G01R33, G06T7, G06T11`, filing year 2017,
cap 5,000), and writes `data/processed/patents.parquet`:

```powershell
python -m src.data.hupd
# expect: candidates=6661 ... final_rows=5000
```

`data/` is git-ignored — a fresh clone has no corpus until you run this.

## Build the search indexes

Downloads the embedding model (~130 MB, once), encodes the corpus on CPU
(several minutes), and builds BM25 + FAISS pairs plus `data/index/manifest.json`.
Papers are indexed automatically by the same command once
`data/processed/papers.parquet` exists; until then they're reported as skipped:

```powershell
python -m src.agents.retriever build
```

Smoke-test retrieval without the UI (also downloads the reranker model ~90 MB
on first use):

```powershell
python -m src.agents.retriever search "MRI tumor image segmentation system"
python -m src.agents.retriever search "MRI tumor image segmentation system" --no-rerank
```

## Run the UI

```powershell
streamlit run app.py
# open http://localhost:8501  (busy port? add --server.port 8502)
```

1. Type an idea → **Explore**: timeline of top-15 patents + top-15 live arXiv papers
   (dates on x-axis, lanes by type, bubble size = relevance). The parser expands the
   idea into features/search queries (see the "Parsed idea" expander; untick
   expansion to search the raw text, which is also the eval ablation arm).
2. **Click a bubble** (or use the dropdown): direct source link, abstract, AI summary
   (generated on first click, then cached globally per document in SQLite — repeat
   clicks by anyone are instant and free), and a relevance note for your idea
   (cached per idea-hash, quotes verified verbatim).
3. **Generate full report**: feature-by-feature judging of the top results, critic
   verification, then the 3-section report (verified evidence table, related work,
   open space + disclaimer). Runs are shareable via `?run=<token>` (30-day retention).

CLI equivalent of the full pipeline:

```powershell
python -m src.orchestrator "A wearable patch that estimates dehydration from sweat conductivity"
```

## Tests

```powershell
python -m pytest tests -q
```

Covers RRF hand-computed values, rerank ordering (stub), parser repair/fallback
(stub LLM), SQLite WAL + cache round-trips + run expiry, quote verification,
judge/critic downgrade rules, writer citation stripping + template fallback,
orchestrator skip-on-judge-failure, and arXiv Atom parsing.

## Rebuilding after config changes

Slice/corpus settings live in `src/config.py` (locked values documented in
`notebooks/01_hupd_metadata_check.ipynb`, Step 5). After changing them:
bump `corpus_version`, re-run `python -m src.data.hupd`, then
`python -m src.agents.retriever build`. Evaluation numbers are only comparable
within one corpus version — see `architecture.md` §13.4.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `LLM unavailable / no provider configured` | Set `OPENROUTER_API_KEY` + `FAST_CHAIN` in `.env` (model IDs must exist on openrouter.ai/models, `:free` suffix for free tier). Retrieval still works without it. |
| Parser fallback banner | Same as above, or the model returned invalid JSON twice — raw-text search is used automatically. |
| Summaries keep regenerating | They shouldn't: check `data/app.db` exists and is writable (WAL). Deleting `data/app.db` clears *all* caches (LLM, summaries, relevance). |
| “Paper index unavailable” at startup | Expected until `papers.parquet` exists; timeline papers come from live arXiv meanwhile. |
| HF download warnings (`unauthenticated requests`) | Harmless for public data/models; set `HF_TOKEN` in `.env` to raise limits. Restart the terminal/kernel after editing `.env`. |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| PowerShell blocks venv activation | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that shell. |

## Data & licences

HUPD patent applications (treat as CC BY-NC-SA 4.0 — conflicting labels; do not
re-host raw data), arXiv metadata via live API (paper licence per arXiv page;
acknowledge arXiv/Cornell), `bge-small-en-v1.5` (MIT), reranker per its model card.
Verify current terms before redistributing anything — details in
`architecture.md` §15. This codebase is MIT-licensed (see `LICENSE`).

## Learn more

- `architecture.md` — full technical design (pipeline, retrieval math, critic, LLM/cache
  layer, evaluation, scaling, open decisions)
- `notebooks/01_hupd_metadata_check.ipynb` — dataset exploration behind the slice lock
- `archive/` — superseded early design docs (local only, git-ignored)
