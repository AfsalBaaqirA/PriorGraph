"""Remote data persistence via a Hugging Face Storage Bucket.

One private *bucket* (``HF_DATA_BUCKET=<user>/priorgraph-data``) mirrors the
local ``data/`` layout using the Hub's S3-like, mutable bucket API — no git
commits, so new slices can be appended as users explore new ideas:

    processed/patents.parquet
    index/patents.vectors.npy | patents.bm25.pkl | patents.doc_ids.npy
    base_manifest.json
    slices/<slice_id>/...          (slice_spec.json, manifest.json, parquet, index/)

Two ways to use it:

* **API sync** (any host): set ``HF_DATA_BUCKET``.  :func:`ensure_base_data`
  pulls the base corpus + indexes at startup when missing, and
  :class:`SliceBucket` uploads completed slices / fetches a slice on a local
  miss before a rebuild starts.
* **Volume mount** (HF Spaces): attach the bucket at ``/app/data`` and leave
  ``HF_DATA_BUCKET`` unset — the app reads/writes the bucket directly.
* **Vercel Blob**: connect a Blob store to the Vercel project (OIDC) or set
  ``BLOB_READ_WRITE_TOKEN``. The same pathnames are then stored in Blob
  instead of the HF bucket. ``STORAGE_BACKEND=vercel-blob|hf`` forces a
  backend; unset auto-detects Blob credentials first, then ``HF_DATA_BUCKET``.

Everything is a no-op when no backend is configured and the local files exist,
so local development keeps using ``data/`` as before.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path

from src.config import CFG, Cfg, load_env_file
from src.data.blobstore import BlobStore, blob_configured

log = logging.getLogger(__name__)

BASE_MANIFEST = "base_manifest.json"
BASE_FILES = (
    "processed/patents.parquet",
    "index/patents.vectors.npy",
    "index/patents.bm25.pkl",
    "index/patents.doc_ids.npy",
)
_INDEX_FILES = ("patents.vectors.npy", "patents.bm25.pkl", "patents.doc_ids.npy")
_base_lock = threading.Lock()


def _hf_token() -> str | None:
    load_env_file()
    return os.environ.get("HF_TOKEN") or None


def data_bucket() -> str:
    load_env_file()
    return (os.environ.get("HF_DATA_BUCKET") or "").strip().strip("/")


def storage_backend() -> str:
    """Active remote storage: ``"vercel-blob"``, ``"hf"``, or ``""`` (none).

    ``STORAGE_BACKEND`` forces a choice; otherwise Vercel Blob credentials
    win over the HF bucket, so connecting a Blob store to the Vercel project
    is enough to switch storage with no other config.
    """
    load_env_file()
    explicit = (os.environ.get("STORAGE_BACKEND") or "").strip().lower()
    if explicit in {"vercel-blob", "blob", "vercel"}:
        return "vercel-blob" if blob_configured() else ""
    if explicit in {"hf", "huggingface", "hugging-face"}:
        return "hf" if data_bucket() else ""
    if explicit:
        return ""
    if blob_configured():
        return "vercel-blob"
    if data_bucket():
        return "hf"
    return ""


def _remote_exists(rel: str, backend: str | None = None) -> bool:
    backend = backend if backend is not None else storage_backend()
    if backend == "vercel-blob":
        return BlobStore().exists(rel)
    if backend == "hf":
        try:
            from huggingface_hub import get_bucket_file_metadata

            get_bucket_file_metadata(data_bucket(), rel, token=_hf_token())
            return True
        except Exception:
            return False
    return False


def _remote_size(rel: str, backend: str | None = None) -> int | None:
    backend = backend if backend is not None else storage_backend()
    try:
        if backend == "vercel-blob":
            return BlobStore().size(rel)
        if backend == "hf":
            from huggingface_hub import get_bucket_file_metadata

            meta = get_bucket_file_metadata(data_bucket(), rel, token=_hf_token())
            return int(meta.size) if getattr(meta, "size", None) is not None else None
    except Exception:
        return None
    return None


def _remote_download(rel: str, dest: Path, backend: str | None = None) -> None:
    backend = backend if backend is not None else storage_backend()
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if backend == "vercel-blob":
        BlobStore().download(rel, dest)
    elif backend == "hf":
        from huggingface_hub import download_bucket_files

        download_bucket_files(data_bucket(), files=[(rel, str(dest))],
                              token=_hf_token(), raise_on_missing_files=True)
    else:
        raise RuntimeError("no remote storage backend configured")


def _remote_upload(source: Path | bytes, rel: str, backend: str | None = None) -> None:
    backend = backend if backend is not None else storage_backend()
    if backend == "vercel-blob":
        BlobStore().upload(rel, source)
    elif backend == "hf":
        from huggingface_hub import batch_bucket_files

        batch_bucket_files(data_bucket(), add=[(source, rel)], token=_hf_token())
    else:
        raise RuntimeError("no remote storage backend configured")


def _remote_list(prefix: str = "", backend: str | None = None) -> list[str]:
    backend = backend if backend is not None else storage_backend()
    if backend == "vercel-blob":
        return BlobStore().list_pathnames(prefix)
    if backend == "hf":
        from huggingface_hub import list_bucket_tree

        return [
            str(item.path).lstrip("/")
            for item in list_bucket_tree(data_bucket(), prefix=prefix or None,
                                         recursive=True, token=_hf_token())
            if getattr(item, "type", None) == "file"
        ]
    return []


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
    """Pull the base corpus + indexes from remote storage if missing.

    The backend is Vercel Blob or the HF bucket (see :func:`storage_backend`).
    Returns True when the base data is available locally afterwards, False when
    no backend is configured (caller may fall back to a local build).  Raises if
    a configured backend cannot be reached or fails verification.
    """
    load_env_file()
    if not force and base_data_ready(cfg):
        return True
    backend = storage_backend()
    if not backend:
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
            missing = [rel for rel in BASE_FILES if not _remote_exists(rel, backend)]
            if missing:
                raise RuntimeError(
                    f"{backend} storage is missing base files: {', '.join(missing)}; "
                    "run scripts/publish_base.py first")
            wanted = [*BASE_FILES]
            if _remote_exists(BASE_MANIFEST, backend):
                wanted.append(BASE_MANIFEST)
            log.info("pulling base corpus from %s storage", backend)
            for rel in wanted:
                _remote_download(rel, tmp / rel, backend)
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
            raise RuntimeError("base data still incomplete after download")
        log.info("base corpus ready from %s storage", backend)
        return True


_raw_lock = threading.Lock()
_raw_years_cache: tuple[set[int], float] | None = None
_RAW_YEARS_TTL_SECONDS = 300.0
_YEAR_TAR_RE = re.compile(r"(?:^|/)(\d{4})\.tar\.gz$")


def ensure_raw_file(rel: str, cfg: Cfg = CFG) -> Path | None:
    """Fetch one raw file (metadata feather / year tarball) from remote storage.

    ``rel`` mirrors the local layout (e.g. ``raw/hf/data/2017.tar.gz``). The
    file is stream-downloaded to a staging path, size-checked against the
    remote object, then atomically moved into place. Returns the local path,
    or None when no backend is configured or the object is absent (callers
    fall back to the official HUPD Hub repo). Local files are returned as-is.
    """
    dest = _local_path(cfg, rel)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    backend = storage_backend()
    if not backend or not _remote_exists(rel, backend):
        return None
    with _raw_lock:
        if dest.is_file() and dest.stat().st_size > 0:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging = dest.parent / f".{dest.name}.download"
        if staging.exists():
            staging.unlink(missing_ok=True)
        try:
            log.info("pulling %s from %s storage", rel, backend)
            _remote_download(rel, staging, backend)
            expected = _remote_size(rel, backend)
            actual = staging.stat().st_size if staging.exists() else 0
            if actual <= 0 or (expected is not None and actual != expected):
                raise RuntimeError(
                    f"size mismatch for {rel}: got {actual}, expected {expected}")
            os.replace(staging, dest)
        except Exception:
            staging.unlink(missing_ok=True)
            raise
        return dest


def bucket_raw_years(force: bool = False) -> set[int]:
    """Years whose tarballs exist in remote storage (cached for 5 minutes)."""
    global _raw_years_cache
    now = time.monotonic()
    if (not force and _raw_years_cache is not None
            and now - _raw_years_cache[1] < _RAW_YEARS_TTL_SECONDS):
        return set(_raw_years_cache[0])
    try:
        names = _remote_list("raw/hf/data/")
    except Exception as exc:
        log.debug("remote year listing failed: %s", exc)
        return set()
    years = {int(m.group(1)) for name in names if (m := _YEAR_TAR_RE.search(name))}
    _raw_years_cache = (set(years), now)
    return years


class SliceBucket:
    """Best-effort upload/download of slice directories via remote storage.

    With an explicit ``bucket`` argument this talks to the HF bucket directly
    (unchanged behaviour). With no argument it follows :func:`storage_backend`:
    Vercel Blob when configured, else the HF bucket named by ``HF_DATA_BUCKET``.
    """

    def __init__(self, bucket: str | None = None, blob: BlobStore | None = None):
        self._blob = blob
        if bucket is None and blob is None and storage_backend() == "vercel-blob":
            self.bucket = ""
            self._blob = BlobStore()
        else:
            self.bucket = (bucket if bucket is not None else data_bucket()).strip("/")

    @property
    def enabled(self) -> bool:
        return bool(self.bucket or self._blob is not None)

    @staticmethod
    def remote_prefix(slice_id: str) -> str:
        return f"slices/{slice_id}"

    def exists(self, slice_id: str) -> bool:
        if not self.enabled:
            return False
        remote = f"{self.remote_prefix(slice_id)}/manifest.json"
        try:
            if self._blob is not None:
                return self._blob.exists(remote)
            from huggingface_hub import get_bucket_file_metadata

            get_bucket_file_metadata(self.bucket, remote, token=_hf_token())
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
            if self._blob is not None:
                for src, remote in payload:
                    self._blob.upload(remote, src)
                # Manifest goes last so a half-uploaded slice never looks complete.
                self._blob.upload(f"{prefix}/manifest.json", manifest)
                log.info("uploaded slice %s to Vercel Blob", slice_id)
                return True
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
            if self._blob is not None:
                remote_names = self._blob.list_pathnames(f"{prefix}/")
            else:
                from huggingface_hub import list_bucket_tree

                remote_names = [
                    str(item.path).lstrip("/")
                    for item in list_bucket_tree(
                        self.bucket, prefix=f"{prefix}/", recursive=True,
                        token=_hf_token())
                    if getattr(item, "type", None) == "file"
                ]
            files: list[tuple[str, str]] = []
            for remote in remote_names:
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
            if self._blob is not None:
                for remote, local in files:
                    self._blob.download(remote, Path(local))
            else:
                from huggingface_hub import download_bucket_files

                download_bucket_files(self.bucket, files=files, token=_hf_token())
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
            log.info("downloaded slice %s from remote storage", slice_id)
            return True
        except Exception:
            log.warning("slice download failed for %s", slice_id, exc_info=True)
            return False
        finally:
            shutil.rmtree(staging, ignore_errors=True)
