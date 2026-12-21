"""Publish local data files to remote storage (Vercel Blob or HF bucket).

One-off helper. Always uploads the base corpus + indexes (18 MB) and
``base_manifest.json``; with ``--years`` / ``--all-tarballs`` it also uploads
the HUPD metadata feather and the selected year tarballs under ``raw/hf/``
(large files use multipart upload on Blob). Generated slices are uploaded
later by the backend itself under ``slices/<slice_id>/``.

Examples:
    # Vercel Blob (connect a private Blob store to the Vercel project, then
    # `vercel env pull` locally, or set BLOB_READ_WRITE_TOKEN):
    python scripts/publish_base.py --storage blob --all-tarballs

    # Hugging Face Storage Bucket (created private if missing):
    python scripts/publish_base.py --storage hf --bucket <user>/priorgraph-data --years 2017
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CFG, load_env_file  # noqa: E402
from src.data.blobstore import BlobStore  # noqa: E402
from src.data.hub import BASE_FILES, BASE_MANIFEST, build_base_manifest  # noqa: E402

RAW_MANIFEST = "raw_manifest.json"


def _local_for(rel: str) -> Path:
    if rel == "processed/patents.parquet":
        return CFG.patents_parquet
    return CFG.processed_dir.parent / rel


def _raw_jobs(years: list[int], all_tarballs: bool) -> list[tuple[Path, str]]:
    jobs: list[tuple[Path, str]] = [(CFG.meta_feather, f"raw/hf/{CFG.meta_feather.name}")]
    tar_dir = CFG.raw_dir / "data"
    if all_tarballs:
        tars = sorted(p for p in tar_dir.glob("*.tar.gz"))
    else:
        tars = [tar_dir / f"{y}.tar.gz" for y in years]
    for tar in tars:
        jobs.append((tar, f"raw/hf/data/{tar.name}"))
    return jobs


def _publish_hf(jobs: list[tuple[Path, str]], manifests: list[tuple[bytes, str]],
                bucket: str, token: str) -> int:
    from huggingface_hub import batch_bucket_files, create_bucket

    create_bucket(bucket, private=True, exist_ok=True, token=token)
    print(f"uploading {len(jobs)} files to HF bucket {bucket} ...")
    batch_bucket_files(bucket, add=[(src, rel) for src, rel in jobs], token=token)
    for data, rel in manifests:
        batch_bucket_files(bucket, add=[(data, rel)], token=token)
    print(f"done: {bucket}")
    print(f"Set HF_DATA_BUCKET={bucket} (and STORAGE_BACKEND=hf) on the backend.")
    return 0


def _publish_blob(jobs: list[tuple[Path, str]], manifests: list[tuple[bytes, str]],
                  access: str) -> int:
    store = BlobStore(access=access)
    if not store.enabled:
        print("No Vercel Blob credentials found. Create a Blob store, connect it "
              "to the backend project, then run `vercel env pull` locally (or set "
              "BLOB_READ_WRITE_TOKEN).", file=sys.stderr)
        return 1
    print(f"uploading {len(jobs)} files to Vercel Blob (access={access}) ...")
    for src, rel in jobs:
        print(f"  {rel} ({src.stat().st_size / 1e6:.1f} MB)")
        store.upload(rel, src)
    for data, rel in manifests:
        store.upload(rel, data)
    print("done: Vercel Blob")
    print("Backend env: connect the store to the backend Vercel project "
          "(OIDC works with no token) or set BLOB_READ_WRITE_TOKEN; "
          "STORAGE_BACKEND=vercel-blob makes it explicit.")
    return 0


def _default_storage() -> str:
    raw = (os.environ.get("STORAGE_BACKEND") or "").strip().lower()
    if raw.startswith(("vercel", "blob")):
        return "blob"
    if raw.startswith("hf"):
        return "hf"
    return "auto"


def main() -> int:
    load_env_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", choices=["auto", "blob", "hf"],
                        default=_default_storage(),
                        help="target storage (default: auto-detect Blob credentials, else HF)")
    parser.add_argument("--bucket", default=os.environ.get("HF_DATA_BUCKET", ""),
                        help="HF bucket id, e.g. user/priorgraph-data (hf mode)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""),
                        help="HF write token (hf mode, or set HF_TOKEN)")
    parser.add_argument("--access", default=os.environ.get("BLOB_ACCESS", "private"),
                        choices=["private", "public"], help="Blob store access mode")
    parser.add_argument("--years", nargs="*", type=int, default=[],
                        help="upload these HUPD year tarballs (+ metadata feather)")
    parser.add_argument("--all-tarballs", action="store_true",
                        help="upload every tarball under data/raw/hf/data (+ feather)")
    args = parser.parse_args()

    jobs: list[tuple[Path, str]] = [(_local_for(rel), rel) for rel in BASE_FILES]
    if args.years or args.all_tarballs:
        jobs += _raw_jobs(args.years, args.all_tarballs)
    missing = [(src, rel) for src, rel in jobs if not src.exists()]
    if missing:
        print("Missing local files; build/download them first:", file=sys.stderr)
        for src, rel in missing:
            print(f"  {rel} ({src})", file=sys.stderr)
        return 1

    manifest = build_base_manifest(CFG)
    manifests: list[tuple[bytes, str]] = [
        (json.dumps(manifest, indent=2).encode("utf-8"), BASE_MANIFEST)]
    raw_jobs = jobs[len(BASE_FILES):]
    if raw_jobs:
        raw_manifest = {"files": {rel: {"bytes": int(src.stat().st_size)}
                                  for src, rel in raw_jobs}}
        manifests.append((json.dumps(raw_manifest, indent=2).encode("utf-8"), RAW_MANIFEST))

    storage = args.storage
    if storage == "auto":
        storage = "blob" if BlobStore(access=args.access).enabled else "hf"

    if storage == "blob":
        return _publish_blob(jobs, manifests, args.access)

    bucket = (args.bucket or "").strip().strip("/")
    token = (args.token or "").strip()
    if not bucket:
        parser.error("--bucket (or HF_DATA_BUCKET) is required for hf storage")
    if not token:
        parser.error("--token (or HF_TOKEN) with write access is required for hf storage")
    return _publish_hf(jobs, manifests, bucket, token)


if __name__ == "__main__":
    raise SystemExit(main())
