"""Real sentence-transformers embedder smoke test.

Skipped automatically if the pinned model can't be loaded (e.g. no network on a
cold cache). When it runs, it proves the pinned model produces normalized
vectors of the expected dimension and that semantically-close code ranks above
unrelated code.
"""

from __future__ import annotations

import math

import pytest

from src.index.embedder import SentenceTransformerEmbedder


@pytest.fixture(scope="module")
def embedder():
    try:
        e = SentenceTransformerEmbedder()
        e.embed(["warmup"])
        return e
    except Exception as exc:
        pytest.skip(f"pinned embedding model unavailable: {exc}")


def test_pinned_model_dim_and_normalized(embedder):
    assert embedder.model_id == "BAAI/bge-small-en-v1.5"
    assert embedder.dim == 384
    v = embedder.embed(["def add(a, b): return a + b"])[0]
    assert len(v) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, abs_tol=1e-3)


def test_semantic_ranking(embedder):
    import numpy as np

    docs = embedder.embed(
        [
            "def add(a, b):\n    return a + b",
            "class HttpServer:\n    def listen(self, port): ...",
        ]
    )
    q = embedder.embed_query("function that sums two numbers")
    sims = [float(np.dot(q, d)) for d in docs]
    assert sims[0] > sims[1]
