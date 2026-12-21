"""Vercel Blob storage backend (official ``vercel-blob`` Python SDK).

Wraps the synchronous API (``vercel.blob.sync``) behind the small surface the
rest of the data layer needs: ``exists`` / ``size`` / ``upload`` / ``download``
/ ``list_pathnames``. Uploads stream from disk; files over
:data:`MULTIPART_THRESHOLD` (the HUPD feather and year tarballs) go through
multipart upload in :data:`PART_SIZE` parts.

Credentials are resolved by the SDK itself: on Vercel, OIDC
(``VERCEL_OIDC_TOKEN`` + ``BLOB_STORE_ID``) after connecting a Blob store to
the project; elsewhere ``BLOB_READ_WRITE_TOKEN`` (``vercel env pull`` fills
``.env.local``). ``BLOB_ACCESS`` selects the store access mode
(``private`` default, ``public`` for public stores).
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

from src.config import load_env_file

log = logging.getLogger(__name__)

MULTIPART_THRESHOLD = 100 * 1024 * 1024  # Vercel recommends multipart above this
PART_SIZE = 64 * 1024 * 1024  # each part except the last must be >= 5 MiB


def blob_configured() -> bool:
    """True when Blob credentials are resolvable (token or OIDC pair)."""
    load_env_file()
    if os.environ.get("BLOB_READ_WRITE_TOKEN") or os.environ.get("VERCEL_BLOB_READ_WRITE_TOKEN"):
        return True
    return bool(os.environ.get("VERCEL_OIDC_TOKEN") and os.environ.get("BLOB_STORE_ID"))


def blob_access() -> str:
    load_env_file()
    access = (os.environ.get("BLOB_ACCESS") or "private").strip().lower()
    return access if access in {"private", "public"} else "private"


def _load_sync_module():
    try:
        from vercel.blob import sync as blob_sync
    except ImportError as exc:  # pragma: no cover - declared in requirements.txt
        raise RuntimeError(
            "vercel-blob is not installed; run pip install -r requirements.txt") from exc
    return blob_sync


class BlobStore:
    """Thin synchronous wrapper over ``vercel.blob.sync``."""

    def __init__(self, client=None, access: str | None = None):
        self._client = client  # injectable fake in tests; None -> real SDK
        self.access = access or blob_access()

    @property
    def enabled(self) -> bool:
        return self._client is not None or blob_configured()

    def _mod(self):
        if self._client is None:
            self._client = _load_sync_module()
        return self._client

    def head(self, pathname: str):
        return self._mod().head_blob(pathname)

    def exists(self, pathname: str) -> bool:
        try:
            self.head(pathname)
            return True
        except FileNotFoundError:  # SDK BlobNotFoundError subclasses this
            return False

    def size(self, pathname: str) -> int | None:
        try:
            return int(self.head(pathname).size)
        except FileNotFoundError:
            return None

    def upload(self, pathname: str, source: Path | bytes) -> None:
        """Upload bytes or a local file (multipart for large files)."""
        mod = self._mod()
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
            if len(data) <= MULTIPART_THRESHOLD:
                mod.put_blob(pathname, data, access=self.access, allow_overwrite=True)
            else:
                with mod.multipart_upload_blob(
                        pathname, access=self.access, allow_overwrite=True) as up:
                    for off in range(0, len(data), PART_SIZE):
                        up.upload_part(data[off:off + PART_SIZE])
            return
        path = Path(source)
        total = path.stat().st_size
        if total <= MULTIPART_THRESHOLD:
            with open(path, "rb") as f:
                mod.put_blob(pathname, f, access=self.access,
                             content_length=total, allow_overwrite=True)
        else:
            with mod.multipart_upload_blob(
                    pathname, access=self.access, allow_overwrite=True) as up:
                with open(path, "rb") as f:
                    while chunk := f.read(PART_SIZE):
                        up.upload_part(chunk)
        log.info("uploaded %s (%d bytes) to Vercel Blob", pathname, total)

    def download(self, pathname: str, dest: Path) -> Path:
        """Stream-download a blob to a local path."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._mod().stream_blob(pathname, access=self.access) as dl:
            with open(dest, "wb") as f:
                for chunk in dl:
                    f.write(chunk)
        return dest

    def list_pathnames(self, prefix: str = "") -> list[str]:
        items = self._mod().query_blobs(prefix=prefix or None)
        return [str(item.pathname) for item in items]
