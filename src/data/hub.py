"""Remote data persistence via a Hugging Face Storage Bucket.

One private *bucket* (``HF_DATA_BUCKET=<user>/priorgraph-data``) mirrors the
local ``data/`` layout using the Hub's S3-like, mutable bucket API — no git
commits, so new slices can be appended as users explore new ideas:

    processed/patents.parquet
    index/patents.faiss | patents.bm25.pkl | patents.doc_ids.npy
    base_manifest.json
    slices/<slice_id>/...          (slice_spec.json, manifest.json, parquet, index/)

Two ways to use it:

* **API sync** (any host): set ``HF_DATA_BUCKET``.  :func:`ensure_base_data`
  pulls the base corpus + indexes at startup when missing, and
  :class:`SliceBucket` uploads completed slices / fetches a slice on a local
  miss before a rebuild starts.
* **Volume mount** (HF Spaces): attach the bucket at ``/app/data`` and leave
  ``HF_DATA_BUCKET`` unset — the app reads/writes the bucket directly.

Everything is a no-op when the env var is unset and the local files exist, so
local development keeps using ``data/`` as before.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
from pathlib import Path

from src.config import CFG, Cfg, load_env_file

log = logging.getLogger(__name__)

BASE_MANIFEST = "base_manifest.json"
BASE_FILES = (
    "processed/patents.parquet",
    "index/patents.faiss",
    "index/patents.bm25.pkl",
    "index/patents.doc_ids.npy",
)
_INDEX_FILES = ("patents.faiss", "patents.bm25.pkl", "patents.doc_ids.npy")
_base_lock = threading.Lock()


def _hf_token() -> str | None:
    load_env_file()
    return os.environ.get("HF_TOKEN") or None


def data_bucket() -> str:
    load_env_file()
    return (os.environ.get("HF_DATA_BUCKET") or "").strip().strip("/")


def base_data_ready(cfg: Cfg = CFG) -> bool:
    """True when the parquet + all three base index files exist locally."""
    if not cfg.patents_parquet.exists():
        return False
    return all((cfg.index_dir / name).exists() for name in _INDEX_FILES)


def _local_path(cfg: Cfg, rel: str) -> Path:
    if rel == "processed/patents.parquet":
        return cfg.patents_parquet
    if rel.startswith("index/"):
        return cfg.index_dir / rel.split("/", 1)[1]
    return cfg.processed_dir.parent / rel


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_base_manifest(cfg: Cfg = CFG) -> dict:
    """Checksums of the base corpus files, used to verify remote downloads."""
    files: dict[str, dict] = {}
    for rel in BASE_FILES:
        path = _local_path(cfg, rel)
        files[rel] = {"bytes": int(path.stat().st_size), "sha256": _sha256(path)}
    return {"version": 1, "files": files}


def _verify_base_tree(tmp: Path) -> None:
    """Validate downloaded files against base_manifest.json when present."""
    for rel in BASE_FILES:
        path = tmp / rel
        if not path.is_file() or path.stat().st_size <= 0:
            raise RuntimeError(f"base data missing or empty: {rel}")
    manifest_path = tmp / BASE_MANIFEST
    if not manifest_path.exists():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files") or {}
    except Exception as exc:
        raise RuntimeError(f"invalid {BASE_MANIFEST}: {exc}") from exc
    for rel, meta in files.items():
        path = tmp / rel
        if not path.is_file():
            raise RuntimeError(f"base manifest lists missing file: {rel}")
        expected_bytes = meta.get("bytes")
        if expected_bytes is not None and path.stat().st_size != int(expected_bytes):
            raise RuntimeError(
                f"size mismatch for {rel}: got {path.stat().st_size}, expected {expected_bytes}")
        expected_sha = meta.get("sha256")
        if expected_sha and _sha256(path) != expected_sha:
            raise RuntimeError(f"checksum mismatch for {rel}")


def ensure_base_data(cfg: Cfg = CFG, force: bool = False) -> bool:
    """Pull the base corpus + indexes from ``HF_DATA_BUCKET`` if missing.

    Returns True when the base data is available locally afterwards, False when
    no bucket is configured (caller may fall back to a local build).  Raises if
    a configured bucket cannot be listed/downloaded or fails verification.
    """
    load_env_file()
    if not force and base_data_ready(cfg):
        return True
    bucket = data_bucket()
    if not bucket:
        return False
    with _base_lock:
        if not force and base_data_ready(cfg):
            return True
        data_root = cfg.processed_dir.parent
        tmp = data_root / ".base-download"
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import download_bucket_files, list_bucket_tree

            token = _hf_token()
            remote = {
                str(item.path).lstrip("/")
                for item in list_bucket_tree(bucket, recursive=True, token=token)
                if getattr(item, "type", None) == "file"
            }
            missing = [rel for rel in BASE_FILES if rel not in remote]
            if missing:
                raise RuntimeError(
                    f"bucket {bucket} is missing base files: {', '.join(missing)}; "
                    "run scripts/publish_base.py first")
            wanted = [*BASE_FILES] + ([BASE_MANIFEST] if BASE_MANIFEST in remote else [])
            files = [(rel, str(tmp / rel)) for rel in wanted]
            for _remote, local in files:
                Path(local).parent.mkdir(parents=True, exist_ok=True)
            log.info("pulling base corpus from bucket %s", bucket)
            download_bucket_files(bucket, files=files, token=token,
                                  raise_on_missing_files=True)
            _verify_base_tree(tmp)
            for rel in BASE_FILES:
                src = tmp / rel
                dst = _local_path(cfg, rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        shutil.rmtree(tmp, ignore_errors=True)
        if not base_data_ready(cfg):
            raise RuntimeError("base data still incomplete after bucket download")
        log.info("base corpus ready from bucket %s", bucket)
        return True


class SliceBucket:
    """Best-effort upload/download of slice directories via the data bucket."""

    def __init__(self, bucket: str | None = None):
        self.bucket = (bucket if bucket is not None else data_bucket()).strip("/")

    @property
    def enabled(self) -> bool:
        return bool(self.bucket)

    @staticmethod
    def remote_prefix(slice_id: str) -> str:
        return f"slices/{slice_id}"

    def exists(self, slice_id: str) -> bool:
        if not self.enabled:
            return False
        try:
            from huggingface_hub import get_bucket_file_metadata

            get_bucket_file_metadata(
                self.bucket, f"{self.remote_prefix(slice_id)}/manifest.json",
                token=_hf_token())
            return True
        except Exception as exc:
            log.debug("remote slice %s not found: %s", slice_id, exc)
            return False

    def upload_slice(self, local_dir: Path, slice_id: str) -> bool:
        """Upload a completed slice directory; returns False on any failure."""
        if not self.enabled:
            return False
        local_dir = Path(local_dir)
        manifest = local_dir / "manifest.json"
        if not manifest.is_file():
            return False
        try:
            status = json.loads(manifest.read_text(encoding="utf-8")).get("status")
        except Exception:
            return False
        if status != "complete":
            return False
        prefix = self.remote_prefix(slice_id)
        files = sorted(
            p for p in local_dir.rglob("*")
            if p.is_file() and not p.name.startswith(".") and ".tmp" not in p.name
            and p.name != "manifest.json"
        )
        payload = [(p, f"{prefix}/{p.relative_to(local_dir).as_posix()}") for p in files]
        try:
            from huggingface_hub import batch_bucket_files

            token = _hf_token()
            if payload:
                batch_bucket_files(self.bucket, add=payload, token=token)
            # Manifest goes last so a half-uploaded slice never looks complete.
            batch_bucket_files(
                self.bucket, add=[(manifest, f"{prefix}/manifest.json")], token=token)
            log.info("uploaded slice %s to bucket %s", slice_id, self.bucket)
            return True
        except Exception:
            log.warning("slice upload failed for %s", slice_id, exc_info=True)
            return False

    def download_slice(self, slice_id: str, dest_dir: Path) -> bool:
        """Fetch a remote slice into ``dest_dir``; returns False if unavailable."""
        if not self.enabled or not self.exists(slice_id):
            return False
        dest_dir = Path(dest_dir)
        prefix = self.remote_prefix(slice_id)
        staging = dest_dir.parent / f".{slice_id}.download"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        try:
            from huggingface_hub import download_bucket_files, list_bucket_tree

            token = _hf_token()
            entries = list(list_bucket_tree(
                self.bucket, prefix=f"{prefix}/", recursive=True, token=token))
            files: list[tuple[str, str]] = []
            for item in entries:
                if getattr(item, "type", None) != "file":
                    continue
                remote = str(item.path).lstrip("/")
                if not remote.startswith(prefix + "/"):
                    continue
                rel = remote[len(prefix) + 1:]
                if not rel or ".." in Path(rel).parts:
                    continue
                files.append((remote, str(staging / rel)))
            if not any(Path(local).name == "manifest.json" for _r, local in files):
                return False
            staging.mkdir(parents=True, exist_ok=True)
            for _remote, local in files:
                Path(local).parent.mkdir(parents=True, exist_ok=True)
            download_bucket_files(self.bucket, files=files, token=token)
            manifest = staging / "manifest.json"
            if not manifest.is_file():
                return False
            if json.loads(manifest.read_text(encoding="utf-8")).get("status") != "complete":
                return False
            dest_dir.mkdir(parents=True, exist_ok=True)
            ordered = sorted(p for p in staging.rglob("*") if p.is_file())
            # Move everything except the manifest first, manifest last.
            for src in ordered:
                if src.name == "manifest.json":
                    continue
                target = dest_dir / src.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, target)
            os.replace(manifest, dest_dir / "manifest.json")
            log.info("downloaded slice %s from bucket %s", slice_id, self.bucket)
            return True
        except Exception:
            log.warning("slice download failed for %s", slice_id, exc_info=True)
            return False
        finally:
            shutil.rmtree(staging, ignore_errors=True)
