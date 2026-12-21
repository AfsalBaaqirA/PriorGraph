"""Vercel container deployment config + data-root behaviour."""
from pathlib import Path

from src.config import DATA_ROOT, CFG, _data_root

ROOT = Path(__file__).resolve().parents[1]


def test_container_deployment_config():
    dockerfile = (ROOT / "Dockerfile.vercel").read_text(encoding="utf-8")
    assert "${PORT:-80}" in dockerfile
    assert "fastembed" in dockerfile.lower()
    assert "install torch" not in dockerfile.lower()
    assert "download.pytorch.org" not in dockerfile.lower()
    # Old Python-function deployment configs were removed.
    for stale in ("pyproject.toml", "vercel.json", "main.py", "Dockerfile"):
        assert not (ROOT / stale).exists(), stale


def test_data_root_env_precedence(monkeypatch):
    monkeypatch.setenv("DATA_DIR", "/tmp/custom-data")
    assert _data_root() == Path("/tmp/custom-data")
    monkeypatch.delenv("DATA_DIR")
    monkeypatch.setenv("VERCEL", "1")
    assert _data_root() == Path("/tmp/priorgraph-data")
    monkeypatch.delenv("VERCEL")
    assert _data_root() == ROOT / "data"


def test_default_paths_under_data_root():
    assert CFG.processed_dir.parent == DATA_ROOT
    assert CFG.patents_parquet == DATA_ROOT / "processed" / "patents.parquet"
    assert CFG.slices_dir == DATA_ROOT / "slices"


def test_ensure_data_ready_pulls_bucket(monkeypatch, tmp_path):
    """Status/retriever path downloads base data synchronously when missing."""
    import src.api as api
    from src.data.hub import ensure_base_data

    calls = []
    monkeypatch.setattr(api, "data_ready", lambda: False if not calls else True)

    def fake_ensure(cfg):
        calls.append(cfg)
        return True

    import src.data.hub as hub
    monkeypatch.setattr(hub, "ensure_base_data", fake_ensure)
    assert api.ensure_data_ready() is True
    assert calls == [api.CFG]
    assert api._build_state["ready"] is True


def test_ensure_data_ready_swallows_failure(monkeypatch):
    import src.api as api
    import src.data.hub as hub

    monkeypatch.setattr(api, "data_ready", lambda: False)

    def boom(cfg):
        raise RuntimeError("bucket unreachable")

    monkeypatch.setattr(hub, "ensure_base_data", boom)
    assert api.ensure_data_ready() is False
    assert "bucket unreachable" in api._build_state["error"]
