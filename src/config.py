"""Project configuration: locked Step-5 slice + pipeline knobs (architecture.md §5)."""
import os
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _data_root() -> Path:
    """Local data directory: ``DATA_DIR`` wins, then /tmp on Vercel, then ./data.

    Vercel Functions have a read-only project filesystem with only /tmp
    writable (500 MB, ephemeral), so deployed instances must keep all runtime
    data (pulled base corpus, model caches) under /tmp.
    """
    env_dir = os.environ.get("DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if os.environ.get("VERCEL"):
        return Path("/tmp/priorgraph-data")
    return ROOT / "data"


DATA_ROOT = _data_root()

if os.environ.get("VERCEL"):
    # Model downloads must also land in writable /tmp, not the read-only bundle.
    os.environ.setdefault("HF_HOME", "/tmp/hf-cache")


def norm_cpc(s: str) -> str:
    """Normalise a CPC label/prefix: uppercase, no spaces, no slashes.

    HUPD labels look like ``A61K3334`` (subgroup digits concatenated), so
    prefixes must be normalised the same way or startswith matching silently fails.
    """
    return re.sub(r"[\s/]", "", str(s)).upper()


@dataclass(frozen=True)
class Cfg:
    # --- Locked Step-5 slice (full-metadata counts, see notebooks/01) ---
    slice_name: str = "medical imaging"
    cpc_prefixes: tuple[str, ...] = ("A61B6", "A61B5", "G01R33", "G06T7", "G06T11")
    year_range: tuple[int, int] = (2017, 2017)
    max_patents: int = 5_000
    sample_seed: int = 42
    force_include_ids: tuple[str, ...] = ()
    corpus_version: str = "v1-medical-2017"

    # --- Idea-driven slices (src/slices/, src/sources/) ---
    slice_max_patents: int = 5_000
    slice_max_papers: int = 2_000
    arxiv_endpoint: str = "https://export.arxiv.org/api/query"
    arxiv_page_size: int = 100
    arxiv_max_pages: int = 3
    arxiv_min_delay_s: float = 3.0
    # Future adapter endpoints (config only; adapters register in src/sources):
    bigquery_project: str = ""
    bigquery_patent_table: str = "patents-public-data.patents.publications"
    patentsview_endpoint: str = "https://search.patentsview.org/api/v1"

    # --- Retrieval / pipeline knobs (architecture.md §5, §7) ---
    k_rrf: int = 60
    n_per_list: int = 50
    n_fused_per_type: int = 30
    n_rerank_per_type: int = 10
    n_judge_per_type: int = 5
    fuzzy_borderline: int = 85
    min_quote_chars: int = 20
    max_seq_length: int = 256
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True
    # Relevance gate on cross-encoder scores (calibrated on in- vs out-of-slice
    # probe queries: relevant docs mostly > -1, off-slice tops at -2.3..-8.4).
    # Below this, results are hidden instead of forcing a top-15. Tune with eval.
    rerank_min_score: float = -1.0
    faiss_index: str = "flat"        # flat | hnsw | ivf (scaling, §16)
    bm25_backend: str = "rank_bm25"  # rank_bm25 | bm25s | fts5 (scaling, §16)
    use_live_lookup: bool = False
    use_llm_second_pass: bool = False

    # --- Paths (under DATA_ROOT; local ./data is git-ignored) ---
    raw_dir: Path = DATA_ROOT / "raw" / "hf"
    processed_dir: Path = DATA_ROOT / "processed"
    index_dir: Path = DATA_ROOT / "index"
    db_path: Path = DATA_ROOT / "app.db"
    meta_feather: Path = DATA_ROOT / "raw" / "hf" / "hupd_metadata_2022-02-22.feather"
    patents_parquet: Path = DATA_ROOT / "processed" / "patents.parquet"
    slices_dir: Path = DATA_ROOT / "slices"

    @property
    def cpc_prefixes_norm(self) -> tuple[str, ...]:
        return tuple(norm_cpc(p) for p in self.cpc_prefixes)


CFG = Cfg()


def load_env_file() -> None:
    """Load project .env into os.environ (existing env vars win). Values never printed."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)
