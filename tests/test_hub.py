"""Remote data bootstrap + slice bucket sync, and router remote fallback."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import huggingface_hub

from src.config import Cfg
from src.data.hub import (BASE_FILES, BASE_MANIFEST, SliceBucket, build_base_manifest,
                          ensure_base_data)


def _cfg(root: Path) -> Cfg:
    return Cfg(
        raw_dir=root / "raw",
        processed_dir=root / "processed",
        index_dir=root / "index",
        db_path=root / "app.db",
        meta_feather=root / "raw" / "meta.feather",
        patents_parquet=root / "processed" / "patents.parquet",
        slices_dir=root / "slices",
    )


def _write_base(cfg: Cfg) -> None:
    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    cfg.patents_parquet.write_bytes(b"parquet-bytes")
    (cfg.index_dir / "patents.vectors.npy").write_bytes(b"vectors")
    (cfg.index_dir / "patents.bm25.pkl").write_bytes(b"bm25")
    (cfg.index_dir / "patents.doc_ids.npy").write_bytes(b"ids")


class FakeHub:
    """In-memory stand-in for the huggingface_hub bucket API."""

    def __init__(self):
        self.files: dict[str, bytes] = {}

    def list_bucket_tree(self, bucket, prefix=None, recursive=None, token=None):
        return [
            SimpleNamespace(type="file", path=path, size=len(data))
            for path, data in sorted(self.files.items())
            if not prefix or path.startswith(prefix)
        ]

    def download_bucket_files(self, bucket, files, token=None,
                              raise_on_missing_files=False):
        for remote, local in files:
            if remote not in self.files:
                if raise_on_missing_files:
                    raise FileNotFoundError(remote)
                continue
            p = Path(local)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.files[remote])

    def batch_bucket_files(self, bucket, add=None, token=None, **_kw):
        for src, remote in add or []:
            data = src if isinstance(src, bytes) else Path(src).read_bytes()
            self.files[remote] = data

    def get_bucket_file_metadata(self, bucket, remote_path, token=None):
        if remote_path not in self.files:
            raise FileNotFoundError(remote_path)
        return SimpleNamespace(size=len(self.files[remote_path]))


@pytest.fixture
def fake_hub(monkeypatch):
    hub = FakeHub()
    for name in ("list_bucket_tree", "download_bucket_files", "batch_bucket_files",
                 "get_bucket_file_metadata"):
        monkeypatch.setattr(huggingface_hub, name, getattr(hub, name))
    return hub


def _publish_fake_base(hub: FakeHub, source_cfg: Cfg) -> None:
    _write_base(source_cfg)
    for rel in BASE_FILES:
        local = source_cfg.patents_parquet if rel == "processed/patents.parquet" \
            else source_cfg.index_dir / rel.split("/", 1)[1]
        hub.files[rel] = local.read_bytes()
    hub.files[BASE_MANIFEST] = json.dumps(build_base_manifest(source_cfg)).encode()


def test_ensure_base_data_skips_when_ready_or_unset(tmp_path, monkeypatch, fake_hub):
    cfg = _cfg(tmp_path)
    _write_base(cfg)
    monkeypatch.setenv("HF_DATA_BUCKET", "")
    assert ensure_base_data(cfg) is True

    empty = _cfg(tmp_path / "empty")
    assert ensure_base_data(empty) is False
    assert not empty.patents_parquet.exists()


def test_ensure_base_data_downloads_and_verifies(tmp_path, monkeypatch, fake_hub):
    source = _cfg(tmp_path / "source")
    _publish_fake_base(fake_hub, source)
    target = _cfg(tmp_path / "target")
    monkeypatch.setenv("HF_DATA_BUCKET", "user/priorgraph-data")

    assert ensure_base_data(target) is True
    assert target.patents_parquet.read_bytes() == b"parquet-bytes"
    assert (target.index_dir / "patents.vectors.npy").read_bytes() == b"vectors"
    assert not (target.processed_dir.parent / ".base-download").exists()


def test_ensure_base_data_rejects_bad_checksum(tmp_path, monkeypatch, fake_hub):
    source = _cfg(tmp_path / "source")
    _publish_fake_base(fake_hub, source)
    manifest = json.loads(fake_hub.files[BASE_MANIFEST])
    manifest["files"]["processed/patents.parquet"]["sha256"] = "0" * 64
    fake_hub.files[BASE_MANIFEST] = json.dumps(manifest).encode()
    target = _cfg(tmp_path / "target")
    monkeypatch.setenv("HF_DATA_BUCKET", "user/priorgraph-data")

    with pytest.raises(RuntimeError, match="checksum mismatch"):
        ensure_base_data(target)
    assert not target.patents_parquet.exists()


def test_ensure_base_data_reports_missing_bucket_files(tmp_path, monkeypatch, fake_hub):
    target = _cfg(tmp_path / "target")
    fake_hub.files["processed/patents.parquet"] = b"x"
    monkeypatch.setenv("HF_DATA_BUCKET", "user/priorgraph-data")
    with pytest.raises(RuntimeError, match="missing base files"):
        ensure_base_data(target)


def _make_slice(root: Path, slice_id: str, status: str = "complete") -> Path:
    d = root / slice_id
    (d / "index").mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps({"slice_id": slice_id, "status": status}))
    (d / "patents.parquet").write_bytes(b"slice-parquet")
    (d / "index" / "patents.vectors.npy").write_bytes(b"slice-vectors")
    (d / "slice_spec.json").write_text("{}")
    return d


def test_slice_bucket_upload_and_download(tmp_path, fake_hub):
    src_root = tmp_path / "src"
    slice_dir = _make_slice(src_root, "fish-abc123")
    bucket = SliceBucket("user/priorgraph-data")

    assert bucket.upload_slice(slice_dir, "fish-abc123") is True
    assert "slices/fish-abc123/manifest.json" in fake_hub.files
    assert "slices/fish-abc123/index/patents.vectors.npy" in fake_hub.files

    dest_root = tmp_path / "dest"
    assert bucket.download_slice("fish-abc123", dest_root / "fish-abc123") is True
    restored = dest_root / "fish-abc123"
    assert (restored / "patents.parquet").read_bytes() == b"slice-parquet"
    assert (restored / "index" / "patents.vectors.npy").read_bytes() == b"slice-vectors"
    assert json.loads((restored / "manifest.json").read_text())["status"] == "complete"
    assert not (dest_root / ".fish-abc123.download").exists()


def test_slice_bucket_skips_incomplete_and_disabled(tmp_path, fake_hub):
    bad = _make_slice(tmp_path / "src", "bad-1", status="failed")
    assert SliceBucket("user/priorgraph-data").upload_slice(bad, "bad-1") is False
    assert not fake_hub.files

    disabled = SliceBucket("")
    assert disabled.enabled is False
    assert disabled.upload_slice(bad, "bad-1") is False
    assert disabled.download_slice("bad-1", tmp_path / "out") is False
    assert disabled.exists("bad-1") is False


def test_router_fetches_remote_slice_before_build(tmp_path, monkeypatch, fake_hub):
    from src.schemas import SliceSpec
    from src.slices.router import SliceRouter
    from src.slices.store import SliceStore
    from src.slices.validation import ValidatedSlice

    cfg = _cfg(tmp_path)
    spec = SliceSpec(slice_name="Remote slice", keywords=["fish"], cpc_prefixes=["G06T7"],
                     arxiv_categories=["cs.CV"], year_min=2018, year_max=2024,
                     max_patents=100, max_papers=50, sources=["arxiv", "hupd"])
    validated = ValidatedSlice(spec=spec, patent_year_range=(2017, 2017),
                               patent_candidate_count=1)
    source_store = SliceStore(cfg=cfg, root=tmp_path / "remote-src")
    remote_dir = _make_slice(tmp_path / "remote-src", source_store.slice_id_for(validated))

    bucket = SliceBucket("user/priorgraph-data")
    assert bucket.upload_slice(remote_dir, source_store.slice_id_for(validated))

    store = SliceStore(cfg=cfg, root=tmp_path / "local-slices")
    import src.slices.router as router_mod
    monkeypatch.setattr(router_mod, "generate_slice_or_fallback",
                        lambda *a, **k: (spec, False))
    router = SliceRouter(cfg=cfg, store=store, bucket=bucket)
    res = router.resolve("fish detection from underwater images", None, use_expansion=True)
    assert res.status == "ready"
    assert res.bundle.slice_id == source_store.slice_id_for(validated)
    assert (store.bundle_dir(res.bundle.slice_id) / "manifest.json").exists()
