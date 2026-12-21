"""Embedding + reranking via fastembed (ONNX) — no PyTorch at runtime.

Same models as the previous sentence-transformers stack:
``BAAI/bge-small-en-v1.5`` for embeddings and the MiniLM-L-6 cross-encoder
for reranking (``cross-encoder/…`` config names are mapped to the ONNX
``Xenova/…`` weights). Both classes expose the small surface the retriever
uses: ``encode(texts) -> float32 array`` and ``predict(pairs) -> scores``.
"""
from __future__ import annotations

import os

import numpy as np

from src.config import Cfg


def _cache_dir() -> str | None:
    return os.environ.get("FASTEMBED_CACHE_PATH") or None


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype("float32")


class FastEmbedder:
    """SentenceTransformer-shaped encoder backed by fastembed TextEmbedding."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name, cache_dir=cache_dir or _cache_dir())

    def encode(self, texts, batch_size: int = 32, **_kwargs) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.empty((0, 0), dtype="float32")
        vectors = np.vstack(list(self._model.embed(items, batch_size=max(batch_size, 1))))
        return _normalize(vectors.astype("float32"))


def load_embedder(cfg: Cfg) -> FastEmbedder:
    return FastEmbedder(cfg.embed_model)


def _onnx_rerank_name(model_name: str) -> str:
    if model_name.startswith("cross-encoder/"):
        return "Xenova/" + model_name.split("/", 1)[1]
    return model_name


class FastEmbedReranker:
    """CrossEncoder-shaped scorer backed by fastembed TextCrossEncoder."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = _onnx_rerank_name(model_name)
        self._model = TextCrossEncoder(self.model_name, cache_dir=cache_dir or _cache_dir())

    def predict(self, pairs, batch_size: int = 32, **_kwargs) -> list[float]:
        pairs = list(pairs)
        if not pairs:
            return []
        query = str(pairs[0][0])
        documents = [str(doc) for _q, doc in pairs]
        raw = list(self._model.rerank(query, documents, batch_size=max(batch_size, 1)))
        if raw and isinstance(raw[0], (tuple, list)):  # (score, index) form
            scores = [0.0] * len(documents)
            for score, idx in raw:
                scores[int(idx)] = float(score)
            return scores
        return [float(s) for s in raw]


def load_reranker(cfg: Cfg) -> FastEmbedReranker:
    return FastEmbedReranker(cfg.rerank_model)
