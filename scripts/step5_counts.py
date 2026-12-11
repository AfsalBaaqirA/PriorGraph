import json, os, re
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download, HfApi

def hf_token() -> str | None:
    """HF_TOKEN from env, else from project .env (value never printed)."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("HF_TOKEN="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                return val or None
    return None

TOKEN = hf_token()
print("HF_TOKEN:", "set (authenticated)" if TOKEN else "not set (unauthenticated)", flush=True)

p = hf_hub_download("HUPD/hupd", "hupd_metadata_2022-02-22.feather", repo_type="dataset", token=TOKEN)
print("downloaded:", p, flush=True)
df = pd.read_feather(p)
print(f"rows={len(df)} cols={len(df.columns)}", flush=True)
df["year"] = pd.to_datetime(df["filing_date"]).dt.year

def norm(s):
    return re.sub(r"[\s/]", "", str(s)).upper()

CANDIDATES = {
    "agriculture sensing": ["A01B79", "A01G25", "A01C21", "A01K29", "G01N33", "G06Q50"],
    "battery tech": ["H01M10", "H01M4", "H02J7", "G01R31", "B60L58"],
    "medical imaging": ["A61B6", "A61B5", "G01R33", "G06T7", "G06T11", "G16H30", "G16H50"],
}
df["_main"] = df["main_cpc_label"].map(norm)

# File sizes from Hub API
info = HfApi(token=TOKEN).dataset_info("HUPD/hupd", files_metadata=True)
sizes = {}
for s in info.siblings or []:
    sz = getattr(s, "size", None) or (getattr(s.lfs, "size", None) if getattr(s, "lfs", None) else None)
    sizes[s.rfilename] = sz

out = {"total_rows": int(len(df)), "year_min": int(df.year.min()), "year_max": int(df.year.max()), "slices": {}}

for name, prefs in CANDIDATES.items():
    pfx = tuple(norm(x) for x in prefs)
    mask = df["_main"].str.startswith(pfx)
    per_year = df.loc[mask].groupby("year").size()
    # any-label (all years): boundary regex on comma-separated cpc_labels string
    alt = "|".join(re.escape(x) for x in pfx)
    any_mask = df["cpc_labels"].fillna("").str.contains(rf"(^|,\s*)({alt})", regex=True)
    per_prefix_total = {pr: int(df["_main"].str.startswith(norm(pr)).sum()) for pr in prefs}
    out["slices"][name] = {
        "main_total_all_years": int(mask.sum()),
        "any_total_all_years": int(any_mask.sum()),
        "per_year_main": {int(k): int(v) for k, v in per_year.items()},
        "per_prefix_main_total": per_prefix_total,
    }
    print(f"\n== {name} == main_total={int(mask.sum())} any_total={int(any_mask.sum())}", flush=True)
    print("per-year (main), recent:", {int(k): int(v) for k, v in per_year.items() if k >= 2013}, flush=True)
    print("per-prefix (main, all years):", per_prefix_total, flush=True)

# Medical imaging cumulative from most recent year backwards (main-label)
med = out["slices"]["medical imaging"]["per_year_main"]
cum, chosen = 0, []
for y in sorted(med, reverse=True):
    cum += med[y]; chosen.append(y)
    print(f"medical cumulative {max(chosen)}-{y}: {cum} (adding {y}: {med[y]}, tar {sizes.get(f'data/{y}.tar.gz')})", flush=True)
    if cum >= 5000:
        break
out["medical_cum_recent"] = {"chosen_years_desc": chosen, "cumulative": cum,
                             "tar_sizes": {y: sizes.get(f"data/{y}.tar.gz") for y in chosen}}
print("\nSUMMARY_JSON_BEGIN")
print(json.dumps(out))
print("SUMMARY_JSON_END")
