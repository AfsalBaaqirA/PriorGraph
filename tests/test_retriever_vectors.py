"""NumPy-vector dense retrieval + fastembed adapter shapes (no downloads)."""
import numpy as np
import pandas as pd
import pytest

from src.agents.embeddings import FastEmbedReranker, FastEmbedder
from src.agents.retriever import build_index, load_block, retriever_from_blocks
from src.config import Cfg


class _FakeEmbedder:
    def encode(self, texts, batch_size=32, **_kw):
        rows = []
        for t in texts:
            low = str(t).lower()
            v = np.array([1.0 if "cat" in low else 0.0,
                          1.0 if "dog" in low else 0.0,
                          1.0], dtype="float32")
            rows.append(v / np.linalg.norm(v))
        return np.vstack(rows).astype("float32")


@pytest.fixture
def block_and_retriever(tmp_path):
    cfg = Cfg(index_dir=tmp_path / "index")
    df = pd.DataFrame({
        "doc_id": ["a", "b", "c"],
        "index_text": ["cat story", "dog tale", "cat and dog"],
    })
    parquet = tmp_path / "patents.parquet"
    df.to_parquet(parquet)
    index_dir = tmp_path / "index"
    build_index(parquet, "patent", cfg, embedder=_FakeEmbedder(), index_dir=index_dir)
    assert (index_dir / "patents.vectors.npy").exists()
    block = load_block(cfg, "patent", parquet, index_dir, "patents")
    retriever = retriever_from_blocks({"patent": block}, cfg, embedder=_FakeEmbedder())
    return retriever


def test_dense_numpy_cosine(block_and_retriever):
    retriever = block_and_retriever
    assert retriever.dense("patent", "cat", k=2)[0] == "a"
    assert retriever.dense("patent", "dog", k=1) == ["b"]


def test_fastembedder_normalizes():
    emb = object.__new__(FastEmbedder)
    emb._model = type("M", (), {
        "embed": staticmethod(lambda docs, batch_size=32: iter(
            [np.array([3.0, 4.0]), np.array([0.0, 2.0])])),
    })()
    out = emb.encode(["x", "y"])
    assert out[0] == pytest.approx([0.6, 0.8])
    assert out[1] == pytest.approx([0.0, 1.0])


@pytest.mark.parametrize("raw,expected", [
    ([0.5, 0.1], [0.5, 0.1]),                      # fastembed >=0.8: plain scores
    ([(0.1, 1), (0.5, 0)], [0.5, 0.1]),            # older: (score, index) pairs
])
def test_reranker_predict_shapes(raw, expected):
    reranker = object.__new__(FastEmbedReranker)
    reranker._model = type("M", (), {
        "rerank": staticmethod(lambda q, docs, batch_size=32: iter(raw)),
    })()
    assert reranker.predict([("q", "doc a"), ("q", "doc b")]) == expected
