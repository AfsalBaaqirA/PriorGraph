# PriorGraph — Prior-Art Explorer: Architecture

**Status:** design document. The system described here is the target design; nothing is
implemented yet, and every quantitative claim marked *(measure)* must be produced by running
the evaluation harness, never guessed. Provider limits, model names, and dataset terms
change over time — verify them at build time.

---

## 1. What this program is

You type an invention idea in plain language. PriorGraph finds patents and research papers
that overlap with it, compares them **feature by feature**, surfaces related work you could
build on, and points out which of your features nothing in the corpus covers. It is a
**prior-art exploration tool, not a legal patentability or novelty opinion**, and that
disclaimer appears on every report it produces.

### 1.1 Scope

- **One technology slice** (one CPC-defined patent area and the matching paper area),
  chosen before building (§6.1). Corpus size is a configuration setting; the initial
  default is ~5,000 patent applications and ~5,000 paper abstracts, and both can grow
  (§16).
- **Local-first and free to run:** local embeddings and indexes, local SQLite, free-tier
  LLM APIs used through a caching provider-fallback layer (§10).
- **One-page Streamlit UI**, no accounts, no database server, no deployment assumptions.
- **Plain Python orchestration.** No LangChain/LlamaIndex — the pipeline is a handful of
  explicit functions so every stage is inspectable from the UI's debug panel.

### 1.2 Non-goals

- Not legal advice and not a complete prior-art search: findings mean “nothing found
  *in this corpus*”, never “this is novel”.
- Patent coverage is bounded by the chosen sources (§6.2–6.5); fields such as
  non-US and very recent filings are invisible unless the optional Google Patents slice
  is added.
- No claim charts, citation/family analysis, multilingual search, or scanned-document
  ingestion. Those are future extensions, out of scope for this design.

### 1.3 Design principles

1. **Retrieval first, LLM second.** The LLM only ever reads documents the retriever
   returned. It never “remembers” prior art, so its knowledge cutoff cannot invent
   citations.
2. **Every coverage claim needs a verbatim quote.** A programmatic check must find the
   judge's quote character-for-character (after normalisation) in the source text;
   otherwise the label is downgraded to `not_supported` (§11). This is the trust core
   of the system.
3. **Cache every LLM/API call** in SQLite keyed by a hash of model + prompt. Repeat
   queries are free, free-tier quotas are respected, and evaluation runs are repeatable.
4. **Strict JSON everywhere.** LLM outputs are validated with Pydantic schemas, retried
   once with the validation error, then the next provider is tried (§10).
5. **Small fast model for parsing/judging, stronger model only for the final prose.**
   Most calls are cheap; the expensive tier writes two short sections.
6. **Code builds the evidence table; the LLM only explains it.** Report section 1 is
   assembled by deterministic code from critic-verified labels, so unverified quotes
   cannot enter the report even if the writer model misbehaves (§8.5).

---

## 2. End-to-end walkthrough

One query, stage by stage. (Example idea and document text are illustrative, invented
for this document — not real corpus records.)

> **User input:** “A wearable patch that measures sweat conductivity during exercise,
> estimates dehydration, and buzzes when the wearer should drink water.”

1. **Parse.** The parser (§8.1) returns an `Idea`: a short title/summary plus atomic
   features — `f1` adhesive skin patch with conductivity electrodes; `f2` sweat
   conductivity sensing; `f3` hydration-level estimation; `f4` threshold-based haptic
   alert — and 6–10 search queries in plain, synonym, and patent-style wording
   (“electrolyte concentration sensing wearable”, “a system comprising … configured to
   …”, …).
2. **Retrieve.** Every query runs against both indexes (patents, papers) through both
   BM25 and dense embeddings. Reciprocal Rank Fusion merges the ~12–20 ranked lists per
   source type into a top 30, then a cross-encoder reranker reorders to top 10 per
   source type (§7).
3. **Judge.** For each of the top results (default: top 5 patents + top 5 papers), the
   judge (§8.3) labels *each feature* `covered`, `partial`, or `not_covered`, and for
   covered/partial must supply a verbatim quote with the field it came from.
4. **Verify.** The critic (§11) normalises quote and source text and checks substring
   containment. Suppose a judge claimed `covered` for `f4` quoting “…vibrotactile
   alert when thresholds are exceeded…”, but that exact wording is absent from the
   document: the label becomes `not_supported`, the failed quote is logged, and it can
   never appear in the report.
5. **Write.** Code computes the open-space feature list (features with no verified
   coverage anywhere) and builds section 1's table from verified rows only. The strong
   model writes sections 2 (related work) and 3 (open space) from verified evidence
   exclusively, then code appends the disclaimer (§8.5).
6. **Persist.** The full run — parsed idea, candidates, judgements, critic checks,
   report, metrics — is stored in SQLite (§12) for debugging and evaluation.

The UI shows progress through these stages and lets you expand any result to see its
per-feature labels *before and after* the critic, rejected quotes struck through.

---

## 3. System overview

```mermaid
flowchart LR
    U["Streamlit UI<br/>app.py"] -->|idea text| ORCH["Orchestrator<br/>src/orchestrator.py"]
    ORCH --> PARSER["Idea parser<br/>agents/parser.py"]
    ORCH --> RET
    ORCH --> JUDGE["Overlap judge<br/>agents/judge.py"]
    ORCH --> CRITIC["Critic<br/>agents/critic.py"]
    ORCH --> WRITER["Report writer<br/>agents/writer.py"]
    subgraph RET["Retriever (agents/retriever.py)"]
        direction TB
        BM25["BM25<br/>rank_bm25"]
        DENSE["Dense<br/>bge-small + FAISS"]
        RRF["RRF fusion k=60<br/>top 30 per source type"]
        RR["Cross-encoder reranker<br/>top 10 per source type"]
        LIVE["Live lookup, optional<br/>arXiv / Semantic Scholar"]
        BM25 --> RRF
        DENSE --> RRF
        RRF --> RR
        LIVE -.-> RR
    end
    CORPUS[("Parquet corpus<br/>patents + papers")] --> BM25
    CORPUS --> DENSE
    subgraph LLMLAYER["src/llm.py"]
        LLM["llm() wrapper<br/>fast / strong tiers<br/>provider fallback + cache"]
        PROV["Gemini · Groq<br/>OpenRouter free · Mistral"]
        LLM --> PROV
    end
    PARSER --> LLM
    JUDGE --> LLM
    CRITIC -. borderline only .-> LLM
    WRITER --> LLM
    DB[("SQLite<br/>LLM/API cache<br/>+ stored runs")]
    LLM <--> DB
    LIVE <--> DB
    ORCH --> DB
    ORCH -->|report| U
```

The pipeline is a linear orchestrator — parse → retrieve → judge → verify → write —
with each stage independently toggleable for evaluation ablations (§13) and wrapped so
a failure degrades to a partial result instead of an exception in the UI (§14).

---

## 4. Target repository layout

```
PriorGraph/
├── README.md                 # what it is, setup, how to run
├── architecture.md           # this document
├── app.py                    # Streamlit UI (one page)
├── src/
│   ├── config.py             # slice choice + all knobs (§5)
│   ├── schemas.py            # Pydantic contracts between stages (§9)
│   ├── llm.py                # provider wrapper, fallback, SQLite cache (§10)
│   ├── orchestrator.py       # run(): the five-stage pipeline (§8.6)
│   ├── data/
│   │   ├── hupd.py           # HUPD patent slice builder (§6.2)
│   │   ├── arxiv.py          # arXiv (+ OpenAlex/S2 top-up) slice builder (§6.3–6.4)
│   │   └── bigquery.py       # optional Google Patents slice (§6.5)
│   └── agents/
│       ├── parser.py         # idea -> features + queries (§8.1)
│       ├── retriever.py      # BM25/FAISS/RRF/reranker + index build (§7, §8.2)
│       ├── judge.py          # per-feature overlap labels + quotes (§8.3)
│       ├── critic.py         # verbatim verification (§11)
│       └── writer.py         # three-section report (§8.5)
├── eval/
│   ├── queries.jsonl         # hand-written test ideas + gold patent ids (§13)
│   ├── run_eval.py           # retrieval + grounding evaluation (§13)
│   └── results.md            # script-generated result tables
├── tests/                    # pytest unit tests (§17)
├── data/                     # git-ignored: processed/*.parquet, index/*, app.db
├── requirements.txt
├── .env.example              # variable names only; real keys stay local (§15)
└── .gitignore
```

`data/` (corpus files, indexes, database) and `archive/` are git-ignored: the corpus is
rebuildable from the data scripts, and archived design iterations stay local.

---

## 5. Configuration and secrets

All behaviour is driven by one frozen dataclass (`src/config.py`) plus environment
variables for credentials. Nothing about the chosen slice is hard-coded in logic.

| Setting | Initial default | Meaning |
|---|---|---|
| `slice_name` | *(chosen per §6.1)* | Human-readable technology area |
| `cpc_prefixes` | *(the slice's codes)* | Patent CPC prefixes defining the slice |
| `year_range` | *(slice years)* | Filing-year window for patents |
| `paper_categories`, `paper_keywords` | *(matching area)* | arXiv categories **and** keyword filter (§6.3) |
| `max_patents`, `max_papers` | `5,000` each | Corpus caps; raise freely (§16) |
| `sample_seed` | `42` | Fixed seed when down-sampling an oversized slice |
| `force_include_ids` | `()` | IDs (eval gold patents) that down-sampling must never drop |
| `corpus_version` | `v1` | Stamped into the index manifest on every rebuild (§6.7) |
| `k_rrf`, `n_per_list` | `60`, `50` | RRF constant and per-list depth (§7.4) |
| `n_fused_per_type` | `30` | Fusion survivors per source type |
| `n_rerank_per_type` | `10` | Reranker output per source type (shown in UI) |
| `n_judge_per_type` | `5` | How many of those actually get judged (§8.3) |
| `fuzzy_borderline` | `85` | rapidfuzz score that triggers the critic's optional second pass (§11) |
| `min_quote_chars` | `20` | Minimum normalised quote length |
| `max_seq_length` | `256` | Embedder/reranker truncation (§7.2) |
| `faiss_index`, `bm25_backend` | `flat`, `rank_bm25` | Scaling switches (§16) |
| `use_live_lookup`, `use_llm_second_pass` | `False`, `False` | Optional features, off by default (§7.5, §11) |
| `db_path` | `data/app.db` | SQLite cache + runs (§12) |

Environment (`.env`, never committed; `.env.example` lists names only):
`FAST_CHAIN`, `STRONG_CHAIN`, `GEMINI_API_KEY`, `GROQ_API_KEY`,
`OPENROUTER_API_KEY`, `MISTRAL_API_KEY`, and optional `SEMANTIC_SCHOLAR_API_KEY`,
`OPENALEX_API_KEY`, `GOOGLE_CLOUD_PROJECT`, `LOG_LEVEL`. A provider with no key is
skipped; with **no keys at all** the app runs in retrieval-only mode (no parsing
expansion, no judging — raw-text search only).

---

## 6. Data layer

### 6.1 Choosing the technology slice

The slice is the first decision; CPC prefixes, paper filters, and eval gold patents all
follow from it. Candidate areas (verify exact CPC meanings in the CPC browser, and
*count what is actually present* — CPC is revised over time and HUPD labels reflect its
snapshot):

| Area | Example patent CPC | Example paper filter |
|---|---|---|
| Agriculture sensing | `A01B 79/` precision farming, `A01G 25/` irrigation, `G01N 33/24` soil analysis, `A01K 29/` livestock | keywords in `cs.CV`, `eess.SP`, `q-bio.QM` |
| Battery tech | `H01M 10/` secondary cells, `H01M 4/` electrodes, `H02J 7/` charging, `G01R 31/36` state testing | `cond-mat.mtrl-sci`, `eess.SY` + battery keywords |
| Medical imaging | `A61B 5/055` MRI, `A61B 6/` X-ray/CT, `G06T 7/0012`, `G16H 30/` image handling | `eess.IV`, `physics.med-ph`, `cs.CV` |

Procedure: load HUPD's metadata table, count applications per CPC prefix per year,
pick an area+years whose count fits the caps (widening to *any* label vs *main* label for
recall), and write the result into `config.py`. Label strings are normalised
(uppercase, spaces removed) before prefix matching on both sides.

### 6.2 Patents (primary): HUPD

- Source: `HUPD/hupd` on Hugging Face — US patent *applications* (not grants) with
  title, abstract, claims, CPC labels, filing dates. Download yearly tarballs and the
  metadata feather with `huggingface_hub`; the scripted `load_dataset` path is no
  longer supported by current `datasets`, and the ~62 GB all-years archive is never
  downloaded. Tarballs are **stream-filtered** (members matched by application number
  against the slice list) — never extracted to disk wholesale.
- Per application keep: `application_number`, `publication_number`, `title`,
  `abstract`, *first claim only* (extracted from the single claims string by regex —
  a heuristic, covered by tests, §17), `main_cpc_label`, `cpc_labels`, `filing_date`.
  The full description is dropped (size, and indexes use title+abstract+claim 1).
- Normalise whitespace everywhere (`" ".join(text.split())`): raw abstracts contain
  hard line breaks that would corrupt verbatim-quote matching later. Drop rows whose
  abstract is under 50 characters.
- Licence discipline: the dataset card and metadata disagree on terms; treat the
  stricter non-commercial share-alike reading as governing, cite the dataset, and do
  not re-host the raw data (§15).

### 6.3 Papers (primary): arXiv bulk metadata

- Use the metadata **dump** (Kaggle `Cornell-University/arxiv` or a mirror), not the
  rate-limited API, for the corpus.
- Filter: category in `paper_categories` **and** at least one `paper_keywords` hit in
  title/abstract. The keyword condition is essential — a category like `cs.CV` alone
  admits thousands of off-area papers.
- URL built as `https://arxiv.org/abs/{id}`; whitespace-normalised as above.

### 6.4 Papers (top-up): OpenAlex / Semantic Scholar

Only if arXiv yields too few in-area abstracts (plausible for journal-heavy areas):
OpenAlex `/works?search=…&filter=has_abstract:true` (rebuild text from
`abstract_inverted_index`: sort words by position), or Semantic Scholar bulk search.
Dedupe across all paper sources by arXiv id → DOI → normalised title, in that order.

### 6.5 Patents (optional add-on): Google Patents public data

BigQuery table `patents-public-data.patents.publications`. One small, column-selective,
dry-run-first query filtering by CPC `LIKE` prefix over the slice's codes, exporting
title/abstract/date to Parquet. This adds post-HUPD and non-US filings; claims are
skipped to keep scans small (these rows index on title+abstract only). Optional and
dropped first if it fights back — HUPD + arXiv is sufficient to ship.

### 6.6 Unified corpus schema

Two Parquet files with identical columns — `data/processed/patents.parquet` and
`papers.parquet`:

| Column | Notes |
|---|---|
| `doc_id` | Primary key: `hupd:<appno>`, `gp:<publication_number>`, `arxiv:<id>`, `oa:<W…>`, `s2:<paperId>` |
| `source`, `source_type` | `hupd`/`google_patents`/`arxiv`/`openalex`/`s2`; `patent`/`paper` |
| `title`, `abstract` | Whitespace-normalised (load-bearing for the critic) |
| `first_claim` | HUPD patents only; empty otherwise |
| `date`, `labels`, `url`, `ext_id`, `licence` | ISO date; main CPC or categories; UI link; publication no./DOI; terms string shown in UI |
| `index_text` | Patents: `title. abstract first_claim`; papers: `title. abstract` |

Row order defines index row ids; `doc_ids.npy` files are saved beside each index (§7.1)
and asserted against the Parquet on load.

### 6.7 Corpus versioning and the manifest

Every index build writes `data/index/manifest.json`: corpus version, counts per
source, CPC prefixes, year range, caps, embedding model + `max_seq_length`, index type
and parameters, build timestamp, and a hash of the ordered doc ids. Rules:

- **Freeze before evaluating.** All reported numbers belong to one corpus version and
  state its size (§13.4).
- Eval gold IDs are always force-included when re-sampling or growing the corpus.

---

## 7. Indexing and retrieval

### 7.1 What is indexed, and why there is no chunking

One index entry per document — **no chunking**:

- Patents: title + abstract + first claim. Papers: title + abstract.

Chunking would multiply index size and complicate quote provenance (a quote must map
back to a whole document field for the critic). Documents here are short; the cost of
no-chunking is truncation: the embedder caps input at `max_seq_length` tokens (default
256; raising it keeps more of claim 1 at speed cost — *(measure)* a setting, §18).

Two **separate index pairs** (patents, papers) guarantee “top-K per source type” is
structural rather than a post-filter, and prevent patents from crowding papers out:

```
data/index/patents.faiss  patents.bm25.pkl  patents.doc_ids.npy
data/index/papers.faiss   papers.bm25.pkl   papers.doc_ids.npy
```

### 7.2 Dense: embeddings + FAISS

- Model `BAAI/bge-small-en-v1.5` (384-dim, MIT) via `sentence-transformers`, local CPU.
  Documents encoded normalised, no prefix; for queries, the bge instruction prefix
  (“Represent this sentence for searching relevant passages: ”) is a config-time
  experiment decided by evaluation, not assumed.
- `faiss.IndexFlatIP(384)` = exact cosine search over unit vectors; at the default
  scale (≈5k vectors/index, ~15 MB total) this is milliseconds per query. Approximate
  indexes enter only at larger scales (§16.2).

### 7.3 Lexical: BM25

`BM25Okapi` (`rank_bm25`) over lowercase regex tokens `[a-z0-9]+(?:[-'][a-z0-9]+)*`
with a small English stop-word list, no stemming initially (stemming is a listed
ablation). BM25 sees the *full* `index_text` (no truncation), complementing the
embedder's cap.

### 7.4 Fusion (RRF) and reranking

Every parser query (6–10) runs through both retrievers on both indexes. Per source
type, ranked lists are fused with Reciprocal Rank Fusion:

```
RRF(d) = Σ_r  1 / (k + rank_r(d))      k = 60, ranks start at 1
```

Top 50 per list feed fusion; **top 30 per source type** survive. RRF is scale-free
(ranks, not scores), so BM25's unbounded scores and cosine similarities merge without
calibration. A cross-encoder reranker (`ms-marco-MiniLM-L-6-v2` default candidate;
`BAAI/bge-reranker-base` the stronger/slower alternative) then scores
`(idea summary, index_text)` pairs — at most 30×2 per query — and keeps **top 10 per
source type** for display. Only the top `n_judge_per_type` (default 5) of each are sent
to the judge; the rest are shown as retrieved-but-not-judged, never implied checked.
Models load once (`st.cache_resource` in the UI).

### 7.5 Live lookup (optional, off by default)

A sidebar toggle sends the top 2–3 parser queries to the arXiv API (respecting its
~1 req/3 s limit) and/or Semantic Scholar; responses are cached in SQLite
(`api_cache`, §12); live hits are embedded on the fly, merged into the paper pool
before reranking, and badged `live` in the UI. **Evaluation never uses live lookup** —
the local corpus is the reproducible ground truth.

---

## 8. Pipeline components

### 8.1 Parser (`src/agents/parser.py`)

Turns free text into an `Idea` (§9): a ≤10-word title, 1–3 sentence summary (the
reranker's query side), 3–6 **atomic** features (one technical element/step each), and
6–10 queries spanning plain wording, synonyms, and patent-style wording. Optional
`cpc_hints` are displayed/logged only (boosting by them is future work, §18). Fast
tier, temperature 0, strict JSON; on validation failure one repair retry, then fallback
to `raw_query()` — the raw text as a single query — with a UI banner. That fallback
path doubles as the “no expansion” ablation arm (§13).
Prompt rule: *use only what the user wrote; never add features.*

### 8.2 Retriever (`src/agents/retriever.py`)

Loads both index pairs + models once, then:

```python
def search(idea: Idea, live: bool = False) -> dict[str, list[Candidate]]:
    """{'patent': top10, 'paper': top10} after RRF + rerank"""
```

Ablation switches: `mode ∈ {bm25, dense, hybrid, hybrid_rerank}` ×
`expansion ∈ {True, False}` — every evaluation row in §13 is a setting of these.
Index building (`python -m src.agents.retriever build`) encodes the Parquet corpus
(batch-encoded, shard-checkpointed at scale, §16.3) and writes FAISS + BM25 + doc-id
arrays + manifest together.

### 8.3 Judge (`src/agents/judge.py`)

One structured fast-tier call per judged document covers **all features at once**.
Per feature it returns `covered` (clearly described) / `partial` (similar or part of
it) / `not_covered` (not described), and for covered/partial it **must** return an
8–40 word `quote` copied exactly from title/abstract/first claim plus the source
`field`; if it cannot find such a quote it must say `not_covered`. The prompt states
explicitly that paraphrasing inside `quote` is forbidden — the critic exists because
models do it anyway (§11), and §13 measures how often.

Cost per user query: 1 parse + up to 10 judge calls (5+5) + 1 writer call ≈ 12 LLM
calls, plus optional critic second passes (§11) — all cacheable (§10.3).

### 8.4 Critic (`src/agents/critic.py`)

See §11. Input `Idea + Candidate + OverlapJudgement`; output `CriticResult` with a
final label per feature. Pure Python + rapidfuzz; LLM touched only in the optional
borderline rescue.

### 8.5 Writer (`src/agents/writer.py`)

Produces exactly three sections, with a strict division of labour:

1. **Possibly already patented or published** — a feature-by-feature table (feature,
   document, label, quote, link) built **by code** from critic-verified
   covered/partial rows. The LLM never sees or edits quotes, so this table cannot
   contain an unverified claim.
2. **Related work that could speed you up** — methods, tools, papers to build on,
   written by the **strong tier** from verified evidence + retrieved titles/abstracts
   only; any `[doc_id]` citation not present in the supplied material is removed by a
   post-check.
3. **Open space** — features with no verified coverage in any judged result. The
   *list* is computed by code; the strong tier writes only the explanation. The
   disclaimer (“exploration, not legal advice”) is appended by code, always.

If the writer fails, sections 2–3 fall back to a deterministic template (top papers,
open features); section 1 is unaffected because code built it.

### 8.6 Orchestrator (`src/orchestrator.py`)

```python
def run(idea_text: str, *, expansion: bool = True, live: bool = False) -> Report:
    idea = parse_idea(idea_text) if expansion else raw_query(idea_text)
    top = retriever.search(idea, live=live)            # {'patent': [...], 'paper': [...]}
    judged = [c for st in ("patent", "paper") for c in top[st][:CFG.n_judge_per_type]]
    results = [(c, critic.verify(idea, c, judge(idea, c))) for c in judged]
    report = write_report(idea, results)
    store_run(...)                                      # SQLite runs table (§12)
    return report
```

Each stage is wrapped: a stage failure yields a partial report (e.g. retrieval-only)
with a banner, never a stack trace (§14).

### 8.7 UI (`app.py`, Streamlit)

One page: idea text box, example-idea dropdown (not from the eval set), Explore button,
`st.status` progress (Parsing → Searching → Judging → Checking quotes → Writing), then
the three sections — section 1 as a table with quote and link columns. Per-result
expanders show every feature's label before/after the critic (failed quotes struck
through as “not supported”). Sidebar: live lookup, LLM second pass, judged count, and
a debug panel (queries, ranks, timings, models used, cache hits, corpus manifest).
Footer: disclaimer + data sources with licences.

---

## 9. Data contracts (Pydantic schemas)

Stage boundaries are typed Pydantic v2 models (`src/schemas.py`); these bounds are
enforced, not aspirational:

| Model | Key fields / constraints |
|---|---|
| `Feature` | `id` (`f1`…), `text` (≥5 chars) — one atomic technical feature |
| `Query` | `text` (≥3 chars), `style ∈ {plain, synonym, patent_style}` |
| `Idea` (parser out) | `title`, `summary`, `features` (3–6), `queries` (6–10), optional `cpc_hints` |
| `Candidate` | `doc_id`, `source`, `source_type ∈ {patent, paper}`, `title`, `abstract`, `first_claim`, `url`, `date`, `labels`, `live`, `rrf_score`, `rerank_score` |
| `FeatureJudgement` | `feature_id`, `label ∈ {covered, partial, not_covered}`, `quote` (required unless not_covered), `field ∈ {title, abstract, first_claim}` |
| `OverlapJudgement` | `doc_id` + one `FeatureJudgement` per feature, in order |
| `QuoteCheck` / `CriticResult` | per-feature `original_label`, `final_label` (adds `not_supported`), `quote`, `status ∈ {ok, no_quote_needed, failed, rescued_by_llm}`, `fuzzy_score` |
| `TableRow` | One verified section-1 row: feature, doc, partial/covered label, quote, URL |
| `Report` | `possibly_patented_or_published` (rows), `related_work_markdown`, `open_space` (feature ids), `open_space_markdown`, `disclaimer`, `cited_doc_ids` |

---

## 10. LLM layer (`src/llm.py`)

### 10.1 The `llm()` wrapper

```python
def llm(system: str, user: str, *, tier: Literal["fast", "strong"],
        schema: type[BaseModel] | None = None, temperature: float = 0.0,
        max_tokens: int = 1500) -> BaseModel | str:
    """Per (provider, model) in the tier's chain:
    cache lookup -> call -> extract/validate JSON -> one repair retry -> store.
    Falls back to the next provider on 429 / error / invalid JSON."""
```

- **Two tiers:** `fast` (small models) for parse/judge/second-pass; `strong` only for
  the writer's prose. Temperature 0 throughout — these are extraction tasks.
- Chains come from `.env`, e.g.
  `FAST_CHAIN=groq:<small>,gemini:<flash-lite class>,openrouter:<model>:free,mistral:<small>`
  and `STRONG_CHAIN=gemini:<stronger>,groq:<larger>,openrouter:<model>:free`.
  Model names/prices/quotas churn; pick live values from each provider console at
  build time (§18) — that is precisely why chains are configuration, not code.
- All providers are called through the `openai` SDK with per-provider `base_url`
  (Gemini's OpenAI-compatible endpoint included; verify at build time, else use
  `google-genai` for Gemini only). Structured-output mode (`json_object`) is requested
  where accepted; Pydantic validation is the real guard either way.

### 10.2 Failure policy

| Condition | Behaviour |
|---|---|
| Cache hit | Return stored response; log `hit`. No network call. |
| HTTP 429 | Mark provider cooling down (respect `Retry-After`, else ~60 s); next provider. |
| Timeout / 5xx | One retry after short jittered backoff, then next provider. |
| Model not found (retired) | Log loudly, skip that chain entry for the session. |
| Invalid JSON | Strip fences → first `{`…last `}` → `json.loads` → Pydantic; on failure, **one** repair retry on the same model carrying the validation error; then next provider. |
| Everything fails | Raise `LLMUnavailable`; caller degrades (§14) — retrieval-only results with a banner. |

Every attempt (hit/ok/rate_limited/error/invalid_json, provider, model, tier, latency)
is appended to `llm_calls` (§12) — this log is what per-model quality comparisons read.

### 10.3 Caching

Key = `sha256(model + system + user + params)`; a fallback answer is cached under the
model that actually produced it. The cache is what makes free-tier budgets survivable
(repeated eval questions cost zero calls) and runs reproducible.

---

## 11. The critic — verbatim trust layer

The judge is an LLM: it will sometimes paraphrase, compress, or invent a quote. The
critic is deterministic code that does not believe it.

### 11.1 Normalisation and the substring rule

Both the quote and the candidate's title/abstract/first-claim are normalised
identically:

1. Unicode NFKC.
2. Curly quotes/apostrophes → ASCII; en/em dashes → `-`.
3. Lowercase.
4. All whitespace runs collapse to single spaces; strip ends.
5. Leading/trailing ellipses and surrounding punctuation stripped from the quote; an
   internal `...` splits the quote and each part (≥ `min_quote_chars`) must match, in
   order.
6. **No stemming, no stop-word removal** — verbatim means verbatim.

A covered/partial judgement passes iff the normalised quote is a **substring** of the
normalised field it names; if it is found in a *different* field of the same document
it passes but is logged as `wrong_field`. `not_covered` needs no quote.

### 11.2 Downgrade rules

| Judge said | Check result | Final label |
|---|---|---|
| covered / partial | quote found verbatim | unchanged (`ok`) |
| covered / partial | missing, too short, or not found | **`not_supported`** — logged with fuzzy score |
| covered / partial | not found, but borderline (below) and second pass confirms | unchanged; displayed quote **replaced by the real source span** (`rescued_by_llm`) |
| not_covered | — | `not_covered` (`no_quote_needed`) |
| Unknown `feature_id` / wrong `doc_id` | — | judgement dropped, logged |
| Feature absent from judge output | — | `not_covered`, logged as `missing_feature` |

`not_supported` rows never enter report section 1; for open-space computation they
count as “no coverage”.

### 11.3 Optional LLM second pass (borderline only)

Triggered only when the substring check fails **and** rapidfuzz `partial_ratio`
between quote and document ≥ `fuzzy_borderline` (default 85, tuned by eyeballing
failures). A fast-tier yes/no call asks whether the *closest real source span* supports
the label for the feature. It can rescue a label but **never create a quote**: the
displayed text is always the genuine span from the source. Off by default; measured
separately when on.

### 11.4 Critic metrics (per run, aggregated by eval)

- `quotes_total`, `quotes_failed_raw` → **quote-fail rate before the critic** —
  what users would have seen without it.
- `quotes_rescued_by_llm`, `labels_downgraded_not_supported`, `wrong_field` count,
  `missing_feature` count, per-model fail rates (weaker judge models fabricate more).
- **Quote-fail rate after the critic**: re-run the verbatim check over every quote in
  the final report. It is 0 by construction; any non-zero value is a bug, reported as
  such.

---

## 12. Persistence (SQLite, `data/app.db`)

Single local file, WAL journal mode, `check_same_thread=False` for Streamlit threads:

```sql
CREATE TABLE llm_cache (        -- key = sha256(model + prompt + params)
  key TEXT PRIMARY KEY, model TEXT, provider TEXT, response TEXT,
  prompt_tokens INTEGER, output_tokens INTEGER, latency_ms INTEGER,
  created_at TEXT DEFAULT (datetime('now')));
CREATE TABLE api_cache (        -- live arXiv / Semantic Scholar responses
  key TEXT PRIMARY KEY, url TEXT, response TEXT,
  created_at TEXT DEFAULT (datetime('now')));
CREATE TABLE llm_calls (        -- every attempt, for debugging + per-model stats
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT (datetime('now')),
  key TEXT, provider TEXT, model TEXT, tier TEXT,
  outcome TEXT,                 -- hit | ok | rate_limited | error | invalid_json
  detail TEXT);
CREATE TABLE runs (             -- full record of every executed query
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT DEFAULT (datetime('now')),
  idea_text TEXT, idea_json TEXT, candidates_json TEXT,
  judgements_json TEXT, critic_json TEXT, report_json TEXT, metrics_json TEXT);
```

Stored runs are also the audit trail behind every reported evaluation number (§13).

---

## 13. Evaluation

Evaluation is a designed subsystem, not an afterthought: the retrieval test measures
whether the right document is found; the grounding test measures whether the judge's
claims about it are true.

### 13.1 Retrieval test

- Select ~30 patents from the frozen corpus (fixed-seed random sample; drop any you
  cannot understand rather than hand-picking easy ones).
- For each, **personally write a 2–4 sentence plain-language description as if it were
  your own new idea** — from one reading, then close the document. Never copy the
  abstract's phrasing, never include title/number/claim wording, write all descriptions
  *before* searching any of them, and never use an LLM to paraphrase (that leaks
  vocabulary and inflates scores). Keep a few with normal technical terms for fairness
  to BM25. Record these in `eval/queries.jsonl` as
  `{"qid", "idea", "gold": "<doc_id>", "notes"}`.
- Run each system; the metric ranks the **patent** list: **Recall@10** (gold patent in
  top 10?) and **MRR** (1/rank within the fused top 30, 0 if absent). Systems without
  the reranker emit their fused top 30; the reranker reorders that same top 30.
- Grid: `{bm25, dense, hybrid, hybrid_rerank} × {expansion, no-expansion}` — 8 rows.
  No-expansion rows need zero LLM calls; expansion rows need ~30 cached parser calls.
- Report bootstrap 95% intervals (resample per-query scores); at n≈30 differences
  under ~0.1 are probably noise — say so. The gold-is-the-source-patent design needs
  no dev/test split by default; if anything is tuned on these ideas, disclose it or
  hold out ~10 run once at the end.

Stored bias, stated in results: descriptions written after reading the patent are
easier than real users' ideas, and other documents describing the same invention count
as misses under this metric. Both go in the limitations.

### 13.2 Grounding test

- Run judge + critic over the top results of the same ideas; report judge call counts,
  **quote-fail rate before vs. after the critic** (§11.4).
- **Hand-check 20 random (result, feature) judgements**: label each yourself
  (covered/partial/not covered) *before* seeing the system's label; report agreement
  x/20 with a confusion note.
- One honest failure-case paragraph from real misses (vocabulary mismatch, claim-1
  truncation, reranker preference, near-duplicate outranking gold, …).

### 13.3 Results artefacts

`eval/run_eval.py` prints and writes `eval/results.md` with the 8-row retrieval table
(recall@10, MRR, median latency) and the grounding table (quotes returned, fail rates,
rescues if enabled, hand-check agreement, judge models used). Every number in the
README comes from this file — and nowhere else.

### 13.4 Comparability rules

Numbers are comparable only on the **same corpus version** (more documents = more
distractors, so recall typically *falls* as the corpus grows). Freeze the corpus
before final numbers (§6.7); after any corpus or backend change (§16), re-run all rows
and report the new size beside every number. Never mix rows across backends or corpus
versions in one table.

---

## 14. Error handling and graceful degradation

| Failure | Behaviour |
|---|---|
| Index files missing | “Build indexes first: `python -m src.agents.retriever build`” |
| Idea < 20 characters | Inline warning; no calls made |
| Parser invalid after retry | Raw-text query path + banner (§8.1) |
| All LLM providers down | Retrieval-only report (ranked lists, no judgements) + banner |
| Judge response invalid twice for a doc | Skip that doc, count it in metrics |
| Writer fails / cites unknown ids | Template sections 2–3; section 1 (code-built) unaffected |
| Live lookup fails | Local corpus only; noted in debug panel |
| Anything else | Log traceback (DEBUG), short friendly UI message, never expose keys/headers |

Invariants: the disclaimer is always rendered; failed-quote evidence is shown struck
through, never hidden; secrets never appear in logs, UI, or stored runs.

---

## 15. Security, privacy, and licensing

- **Secrets:** `.env`, Kaggle/Google credentials, `data/`, and logs are git-ignored
  before the first commit; run a secret scan before every push; rotate any key that
  ever reaches a commit. Prompts are logged only at DEBUG; keys/headers never.
- **Privacy:** free-tier LLM providers may log or train on prompts — the UI warns users
  not to paste a real unpublished invention. Runs stay in the local `data/app.db`
  (git-ignored), with a clear-cache control. Never deploy publicly on personal keys.
- **Licences** — verify current terms at build time and attribute in the README/UI:

  | Source | Terms to respect |
  |---|---|
  | HUPD | Conflicting card/metadata labels → treat as non-commercial share-alike; cite Suzgun et al.; do not re-host raw data |
  | arXiv metadata | Metadata terms per source page; store title/abstract/id only, link out, acknowledge arXiv/Cornell |
  | OpenAlex | CC0 — acknowledge |
  | Semantic Scholar | API terms per site — check before storing abstracts; attribute AI2 |
  | Google Patents public data | CC BY 4.0 (IFI CLAIMS Patent Services and Google) — attribute exactly |
  | `bge-small-en-v1.5` / reranker | Model-card terms (check reranker data terms); credit BAAI etc. |
  | This codebase | MIT or Apache-2.0 (`LICENSE` file) |

---

## 16. Scaling the corpus

Defaults are a starting size, not a ceiling: raise `max_patents`/`max_papers`, widen
CPC prefixes or years, rebuild (§6.7). The switches below exist so growth is a config
change plus a rebuild — *(all figures here are estimates; measure on your machine)*.

### 16.1 Storage per 100k documents (estimate)

| Item | Per 100k docs | Notes |
|---|---|---|
| FAISS FlatIP, 384-dim float32 | ~150 MB | The vectors themselves |
| HNSW (M=32) | ~150 MB + ~25–30 MB graph | |
| IVF-PQ (e.g. 48-byte codes) | ~5–10 MB | At some recall cost |
| Parquet text | ~100–300 MB (patents) | Papers ≈ half |
| `rank_bm25` in RAM | ~1–3 GB | Python dicts/doc — first thing to break |
| `bm25s` / SQLite FTS5 | ~text size, on disk | Sparse/on-disk inverted indexes |

### 16.2 FAISS: when to leave exact search

| Vectors/index | Suggested index | Why |
|---|---|---|
| up to ~200k–500k | `IndexFlatIP` (exact) | Milliseconds/query; exact; nothing to tune |
| ~500k – a few million | `IndexHNSWFlat` (M=32, efSearch 64–256) | Near-flat recall; no training; more RAM |
| millions+, low RAM | `IndexIVFFlat` / `IndexIVFPQ` | `nlist ≈ 4–16·√N`; train on ≥30–50×`nlist`; tune `nprobe` |

Switch only when flat is *measurably* slow (>~100 ms/query) or doesn't fit; on switching,
measure recall-vs-flat on 200 sample queries (aim ≥0.95) and re-run eval (§13.4).
Keep raw vectors (float16 `.npy` shards) so any index rebuilds without re-embedding.

### 16.3 Embedding at scale

Batch-encode from Parquet in shards with atomic checkpoint files (skip existing shards
on resume; write-temp-then-rename so a crash never leaves a half shard). Laptop CPU
encodes on the order of tens–~150 short docs/s at 256 tokens *(measure)* — minutes at
default scale, tens of minutes per 100k; a free GPU session is ~10× faster. Query-side
encoding stays on CPU (milliseconds).

### 16.4 BM25 at scale

| Backend | Regime | Notes |
|---|---|---|
| `rank_bm25` | ≤ ~50k docs/index | Scores every doc per query; Python-dict memory |
| `bm25s` | to a few million | Same scoring, sparse scipy matrix, on disk; easiest swap (keep tokeniser) |
| SQLite FTS5 | incremental/low-RAM | `bm25()` rank function; different tokeniser/defaults — re-run eval after switching (escape `MATCH` input) |

### 16.5 Updates: rebuild from shards, don't mutate

Embed only new documents into new shards; rebuild FAISS/BM25 artifacts from the shard
set (BM25 IDF changes globally on any add, so it always rebuilds; FTS5 is the exception
that supports incremental `INSERT`/`DELETE`). Each rebuild emits a fresh manifest
(§6.7) and bumps `corpus_version`.

### 16.6 Reranker/judge cost does not scale with corpus

Reranking is always 30→10 per type; judging is capped by `n_judge_per_type`. Corpus
growth costs only index-build time and BM25/ANN query latency.

---

## 17. Testing

`pytest -q`, focused on the deterministic core (the pipeline's trust properties):

- `test_rrf.py` — hand-computed fusion example.
- `test_critic.py` — exact match, whitespace/curly-quote/dash normalisation, ellipsis
  parts, too-short quote, paraphrase **must fail**, wrong-field acceptance+logging.
- `test_first_claim.py` — claim-1 extraction on representative claim strings.
- `test_schemas.py` — feature/query count bounds enforced; judge quote required iff
  covered/partial.
- Cache test: identical `llm()` call twice → second is a `hit`, zero network.

Integration behaviour (retrieval quality, judge agreement) is evaluated, not unit
tested (§13).

---

## 18. Limitations, assumptions, open decisions

**Inherent limitations**

- One English-language technology slice; “no coverage found” means none *in this corpus*.
- Embedder truncation can cut claim 1 (256-token default) — BM25 still sees full text.
- The judge's `partial` band is genuinely fuzzy; hand-check agreement (§13.2) is the
  honest measure of it, with a single labeller.
- Retrieval eval ideas are written after reading their gold patents (easier than real
  usage); n≈30 makes small gaps noise.

**Open decisions (resolve by measurement, then record here)**

1. Final slice: CPC prefixes, years, paper categories/keywords (§6.1 counts).
2. Live provider model names + chain order/limits per tier (§10) — consoles churn.
3. Reranker model (MiniLM vs bge-reranker-base) by latency/quality (§7.4).
4. bge query-instruction prefix on/off; `max_seq_length` 256 vs 384/512 (§7.1–7.2).
5. `n_judge_per_type` under real free-tier quotas (§8.3); `fuzzy_borderline` (§11.3).
6. Whether `cpc_hints` should boost matching patents (§8.1) — currently display-only.
7. Corpus growth triggers (§16) once measured latencies justify switching backends.

---

## Appendix — Glossary

- **BM25** — classic lexical ranking over term frequencies; strong on exact technical
  vocabulary, blind to synonyms.
- **Dense retrieval** — embedding documents/queries into vectors and searching by
  cosine similarity; captures paraphrase, can miss exact terms. Hybrid = both.
- **RRF (Reciprocal Rank Fusion)** — merges ranked lists by rank only (§7.4).
- **Cross-encoder reranker** — a model that reads query+document *together* to rescore
  a shortlist; far more accurate than bi-encoder retrieval, too slow for full corpus.
- **Verbatim quote / critic** — a supporting quotation checked character-for-character
  against the source by deterministic code (§11).
- **Recall@10 / MRR** — fraction of eval ideas whose gold patent appears in the top 10,
  and mean reciprocal rank of the gold patent (§13.1).
- **CPC** — Cooperative Patent Classification; the label space defining the slice.
- **Corpus freeze** — fixing corpus version before measuring, so numbers stay comparable
  (§6.7, §13.4).
