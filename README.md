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
HF_TOKEN=hf_...                  # Hugging Face read-only token (optional, public data)
OPENROUTER_API_KEY=sk-or-...     # OpenRouter key — powers the AI features
FAST_CHAIN=openrouter:google/gemma-4-31b-it:free,openrouter:meta/muse-ember-1.1:free,openrouter:nvidia/nemotron-3.5-lightning:free
```

Pick any current `:free` model from openrouter.ai/models (filter "Free") and put it
after `openrouter:` in `FAST_CHAIN`. Listing 2–3 works as fallbacks. Without a key the
timeline/retrieval still run; AI summaries and parsing fall back gracefully.

## Run

First time only — build the patent corpus and search indexes (downloads ~5 GB,
takes a few minutes):

```powershell
python -m src.data.hupd
python -m src.agents.retriever build
```

Then start the app:

```powershell
streamlit run app.py
```

Open http://localhost:8501, type an idea, click **Explore**.

## Tests

```powershell
python -m pytest tests -q
```

## Learn more

- [architecture.md](architecture.md) — full technical design
- `notebooks/01_hupd_metadata_check.ipynb` — dataset exploration behind the slice choice

Licence: MIT (see `LICENSE`). Data sources/licences: see `architecture.md` §15.
