"""Source adapters: modular fetchers that map external data to the unified schema.

Register a new adapter here (class with ``name``, ``source_type`` and
``fetch(validated_slice) -> list[dict]``) and it becomes available to slice
building without touching retrieval, the API, or the UI.
"""
from src.config import CFG, Cfg

_REGISTRY: dict[str, type] = {}


def register_adapter(name: str, cls: type) -> None:
    _REGISTRY[name] = cls


def _load_builtin(name: str) -> type:
    if name == "arxiv":
        from src.sources.arxiv import ArxivAdapter
        return ArxivAdapter
    if name == "hupd":
        from src.sources.hupd import HupdAdapter
        return HupdAdapter
    raise KeyError(f"unknown source adapter: {name}")


def get_adapter(name: str, cfg: Cfg = CFG):
    cls = _REGISTRY.get(name) or _load_builtin(name)
    _REGISTRY[name] = cls
    return cls(cfg=cfg)


def implemented_sources() -> tuple[str, ...]:
    return ("arxiv", "hupd")
