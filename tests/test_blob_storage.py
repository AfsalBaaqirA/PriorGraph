"""Vercel Blob storage backend: BlobStore wrapper, hub dispatch, raw files."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.data.blobstore as blobstore_mod
import src.data.hub as hub
from src.config import Cfg
from src.data.blobstore import BlobStore
from src.data.hub import (BASE_FILES, BASE_MANIFEST, SliceBucket, bucket_raw_years,
                          build_base_manifest, ensure_base_data, ensure_raw_file)


def _cfg(root: Path) -> Cfg:
    return Cfg(
        raw_dir=root / "raw" / "hf",
        processed_dir=root / "processed",
        index_dir=root / "index",
        db_path=root / "app.db",
        meta_feather=root / "raw" / "hf" / "hupd_metadata_2022-02-22.feather",
        patents_parquet=root / "processed" / "patents.parquet",
        slices_dir=root / "slices",
    )


class _FakeDownload:
    def __init__(self, data: bytes):
        self._data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __iter__(self):
        for off in range(0, len(self._data), 4):
            yield self._data[off:off + 4]


class _FakeMultipart:
    def __init__(self, files: dict, pathname: str):
        self._files, self.pathname, self.parts = files, pathname, []
        self.result = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self._files[self.pathname] = b"".join(self.parts)
            self.result = SimpleNamespace(pathname=self.pathname)
        return False

    def upload_part(self, body, content_length=None):
        self.parts.append(bytes(body))


class FakeBlobModule:
    """In-memory stand-in for vercel.blob.sync."""

    BlobNotFoundError = FileNotFoundError

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.multipart_calls = 0

    def head_blob(self, pathname):
        if pathname not in self.files:
            raise FileNotFoundError(pathname)
        return SimpleNamespace(pathname=pathname, size=len(self.files[pathname]))

    def put_blob(self, pathname, body, access, content_length=None,
                 allow_overwrite=False, **_kw):
        data = body.read() if hasattr(body, "read") else bytes(body)
        self.files[pathname] = data
        return SimpleNamespace(pathname=pathname, url=f"https://fake/{pathname}")

    def stream_blob(self, pathname, access):
        if pathname not in self.files:
            raise FileNotFoundError(pathname)
        return _FakeDownload(self.files[pathname])

    def query_blobs(self, prefix=None, **_kw):
        return iter([
            SimpleNamespace(pathname=p, size=len(d))
            for p, d in sorted(self.files.items())
            if not prefix or p.startswith(prefix)
        ])

    def multipart_upload_blob(self, pathname, access, allow_overwrite=False, **_kw):
        self.multipart_calls += 1
        return _FakeMultipart(self.files, pathname)


@pytest.fixture
def fake_blob():
    module = FakeBlobModule()
    return module, BlobStore(client=module)


@pytest.fixture
def blob_backend(monkeypatch, fake_blob):
    _module, store = fake_blob
    monkeypatch.setenv("STORAGE_BACKEND", "vercel-blob")
    monkeypatch.setenv("BLOB_READ_WRITE_TOKEN", "test-token")
    monkeypatch.setattr(hub, "BlobStore", lambda *a, **k: store)
    return fake_blob


def test_blobstore_small_roundtrip(fake_blob, tmp_path):
    module, store = fake_blob
    store.upload("processed/patents.parquet", b"parquet-bytes")
    assert store.exists("processed/patents.parquet")
    assert store.size("processed/patents.parquet") == len(b"parquet-bytes")
    assert not store.exists("nope.parquet")
    assert store.size("nope.parquet") is None

    dest = tmp_path / "out" / "patents.parquet"
    store.download("processed/patents.parquet", dest)
    assert dest.read_bytes() == b"parquet-bytes"
    assert store.list_pathnames("processed/") == ["processed/patents.parquet"]
    assert module.multipart_calls == 0


def test_blobstore_large_file_uses_multipart(fake_blob, tmp_path, monkeypatch):
    module, store = fake_blob
    monkeypatch.setattr(blobstore_mod, "MULTIPART_THRESHOLD", 10)
    monkeypatch.setattr(blobstore_mod, "PART_SIZE", 8)
    src = tmp_path / "2017.tar.gz"
    payload = b"x" * 25
    src.write_bytes(payload)
    store.upload("raw/hf/data/2017.tar.gz", src)
    assert module.multipart_calls == 1
    assert module.files["raw/hf/data/2017.tar.gz"] == payload


def _write_base(cfg: Cfg) -> None:
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    cfg.patents_parquet.write_bytes(b"parquet-bytes")
    (cfg.index_dir / "patents.vectors.npy").write_bytes(b"vectors")
    (cfg.index_dir / "patents.bm25.pkl").write_bytes(b"bm25")
    (cfg.index_dir / "patents.doc_ids.npy").write_bytes(b"ids")


def test_ensure_base_data_from_blob(blob_backend, tmp_path):
    module, _store = blob_backend
    source = _cfg(tmp_path / "source")
    _write_base(source)
    for rel in BASE_FILES:
        local = source.patents_parquet if rel == "processed/patents.parquet" \
            else source.index_dir / rel.split("/", 1)[1]
        module.files[rel] = local.read_bytes()
    module.files[BASE_MANIFEST] = json.dumps(build_base_manifest(source)).encode()

    target = _cfg(tmp_path / "target")
    assert ensure_base_data(target) is True
    assert target.patents_parquet.read_bytes() == b"parquet-bytes"
    assert (target.index_dir / "patents.vectors.npy").read_bytes() == b"vectors"


def test_ensure_base_data_blob_missing_file(blob_backend, tmp_path):
    module, _store = blob_backend
    module.files["processed/patents.parquet"] = b"x"
    with pytest.raises(RuntimeError, match="missing base files"):
        ensure_base_data(_cfg(tmp_path / "target"))


def test_ensure_raw_file_and_years_from_blob(blob_backend, tmp_path, monkeypatch):
    module, _store = blob_backend
    module.files["raw/hf/data/2016.tar.gz"] = b"tar-2016"
    module.files["raw/hf/data/2017.tar.gz"] = b"tar-2017"
    module.files["raw/hf/data/sample-jan-2016.tar.gz"] = b"sample"
    monkeypatch.setattr(hub, "_raw_years_cache", None)

    assert bucket_raw_years() == {2016, 2017}
    module.files["raw/hf/data/2018.tar.gz"] = b"tar-2018"
    assert bucket_raw_years() == {2016, 2017}  # cached
    assert bucket_raw_years(force=True) == {2016, 2017, 2018}

    cfg = _cfg(tmp_path / "data")
    path = ensure_raw_file("raw/hf/data/2017.tar.gz", cfg)
    assert path == cfg.raw_dir / "data" / "2017.tar.gz"
    assert path.read_bytes() == b"tar-2017"
    assert ensure_raw_file("raw/hf/data/1999.tar.gz", cfg) is None


def _make_slice(root: Path, slice_id: str, status: str = "complete") -> Path:
    d = root / slice_id
    (d / "index").mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"slice_id": slice_id, "status": status}))
    (d / "patents.parquet").write_bytes(b"slice-parquet")
    (d / "index" / "patents.vectors.npy").write_bytes(b"slice-vectors")
    (d / "slice_spec.json").write_text("{}")
    return d


def test_slice_bucket_blob_roundtrip(fake_blob, tmp_path):
    module, store = fake_blob
    bucket = SliceBucket(blob=store)
    assert bucket.enabled
    slice_dir = _make_slice(tmp_path / "src", "fish-abc")
    assert bucket.upload_slice(slice_dir, "fish-abc") is True
    assert "slices/fish-abc/manifest.json" in module.files
    assert bucket.exists("fish-abc")

    dest = tmp_path / "dest" / "fish-abc"
    assert bucket.download_slice("fish-abc", dest) is True
    assert (dest / "patents.parquet").read_bytes() == b"slice-parquet"
    assert json.loads((dest / "manifest.json").read_text())["status"] == "complete"

    bad = _make_slice(tmp_path / "src2", "bad-1", status="failed")
    assert bucket.upload_slice(bad, "bad-1") is False


def test_hupd_download_year_prefers_blob(blob_backend, tmp_path, monkeypatch):
    module, _store = blob_backend
    module.files["raw/hf/data/2018.tar.gz"] = b"tar-2018"
    import src.data.hupd as hupd

    cfg = _cfg(tmp_path / "data")
    monkeypatch.setattr(hupd, "CFG", cfg)

    def _official(*a, **k):  # pragma: no cover - must not be reached
        raise AssertionError("official HUPD download should not be used")

    monkeypatch.setattr(hupd, "hf_hub_download", _official)
    paths = hupd.download_year_tars([2018])
    assert paths == [cfg.raw_dir / "data" / "2018.tar.gz"]
    assert paths[0].read_bytes() == b"tar-2018"


def test_validation_uses_blob_years(tmp_path, monkeypatch):
    import src.slices.validation as val
    from src.schemas import SliceSpec
    from src.slices.validation import validate_slice_spec

    monkeypatch.setattr(val, "cached_year_tars", lambda: {})
    monkeypatch.setattr(val, "bucket_raw_years", lambda: {2016, 2017})
    monkeypatch.setattr(val, "_candidate_count", lambda *a, **k: 3)
    raw = SliceSpec(keywords=["MRI"], cpc_prefixes=["A61B5"], arxiv_categories=["cs.CV"],
                    year_min=2013, year_max=2024)
    v = validate_slice_spec(raw, cfg=_cfg(tmp_path))
    assert v.patent_year_range == (2016, 2017)
