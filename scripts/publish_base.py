"""Publish the local base corpus + indexes to a Hugging Face Storage Bucket.

One-off helper (requires an HF token with write access):

    python scripts/publish_base.py --bucket <user>/priorgraph-data

The bucket is created private if missing. It then receives the immutable base
files (``processed/patents.parquet``, ``index/patents.*``) plus
``base_manifest.json`` (sizes + SHA-256) that ``ensure_base_data()`` verifies on
the backend at startup. New slices are uploaded to the same bucket later by the
backend itself under ``slices/<slice_id>/``.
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
from src.data.hub import BASE_FILES, BASE_MANIFEST, build_base_manifest  # noqa: E402


def main() -> int:
    load_env_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=os.environ.get("HF_DATA_BUCKET", ""),
                        help="bucket id, e.g. user/priorgraph-data (or set HF_DATA_BUCKET)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN", ""),
                        help="HF write token (or set HF_TOKEN)")
    args = parser.parse_args()

    bucket = (args.bucket or "").strip().strip("/")
    token = (args.token or "").strip()
    if not bucket:
        parser.error("--bucket (or HF_DATA_BUCKET) is required")
    if not token:
        parser.error("--token (or HF_TOKEN) with write access is required")

    local_paths = [CFG.patents_parquet] + [
        CFG.index_dir / rel.split("/", 1)[1] for rel in BASE_FILES[1:]
    ]
    if not all(p.exists() for p in local_paths):
        print("Missing local base files; build the corpus/indexes first.", file=sys.stderr)
        for rel, p in zip(BASE_FILES, local_paths):
            print(f"  {rel} ({p})", file=sys.stderr)
        return 1

    from huggingface_hub import batch_bucket_files, create_bucket

    create_bucket(bucket, private=True, exist_ok=True, token=token)

    manifest = build_base_manifest(CFG)
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    add = [(CFG.patents_parquet, "processed/patents.parquet")]
    for rel in BASE_FILES[1:]:
        add.append((CFG.index_dir / rel.split("/", 1)[1], rel))
    print(f"uploading {len(add)} base files to bucket {bucket} ...")
    batch_bucket_files(bucket, add=add, token=token)
    batch_bucket_files(bucket, add=[(manifest_bytes, BASE_MANIFEST)], token=token)
    total = sum(v["bytes"] for v in manifest["files"].values())
    print(f"done: {bucket} ({total / 1e6:.1f} MB base data + {BASE_MANIFEST})")
    print(f"Set HF_DATA_BUCKET={bucket} on the backend host (or attach the bucket "
          "as a volume at /app/data and leave HF_DATA_BUCKET unset).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
