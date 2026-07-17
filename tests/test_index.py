import shutil
from pathlib import Path

import pytest

from src.common.types import Chunk, EdgeKind
from src.index.bm25_store import BM25KeywordStore
from src.index.chroma_store import ChromaVectorStore
from src.index.fake_embedder import FakeEmbedder
from src.index.graph import build_graph
from src.index.indexer import Indexer
from src.index.manifest import EmbeddingModelMismatch, Manifest
from src.index.tokenize import tokenize
from src.ingest.pipeline import ingest_path

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def _chunk(cid_file: str, text: str, name: str, blob: str = "b1") -> Chunk:
    return Chunk(cid_file, 1, 5, "python", text, blob, symbol_name=name)


def test_tokenize_splits_identifiers():
    toks = set(tokenize("getUserName snake_case_name"))
    assert "getusername" in toks
    assert "user" in toks
    assert "name" in toks
    assert "snake" in toks


def test_vector_store_roundtrip(tmp_path):
    emb = FakeEmbedder()
    store = ChromaVectorStore(path=str(tmp_path / "chroma"), collection="test_vec")
    chunks = [
        _chunk("a.py", "def add numbers together", "add"),
        _chunk("b.py", "class Service handles requests", "Service"),
    ]
    store.upsert(chunks, emb.embed([c.text for c in chunks]))
    assert store.count() == 2

    hits = store.search(emb.embed_query("add numbers"), k=2)
    assert hits
    assert hits[0].chunk.symbol_name == "add"
    assert hits[0].chunk.file == "a.py"

    store.delete_by_file("a.py")
    assert store.count() == 1


def test_bm25_exact_identifier_match(tmp_path):
    store = BM25KeywordStore(path=str(tmp_path))
    chunks = [
        _chunk("a.py", "def compute_total(items): return sum(items)", "compute_total"),
        _chunk("b.py", "def greet(name): return name", "greet"),
    ]
    store.index(chunks)
    hits = store.search("compute_total", k=2)
    assert hits and hits[0].chunk.symbol_name == "compute_total"


def test_bm25_persists_and_deletes(tmp_path):
    store = BM25KeywordStore(path=str(tmp_path))
    store.index([_chunk("a.py", "alpha beta", "alpha"), _chunk("b.py", "gamma", "gamma")])
    reloaded = BM25KeywordStore(path=str(tmp_path))
    assert reloaded.count() == 2
    reloaded.delete_by_file("a.py")
    assert reloaded.count() == 1
    assert not reloaded.search("alpha", k=3)


def test_symbol_graph_edges_and_neighbors(tmp_path):
    result = ingest_path(FIXTURE)
    graph = build_graph(result, path=str(tmp_path))

    assert graph.get("app.py::Service") is not None
    method_ids = {s.id for s in graph.neighbors("app.py::Service", {EdgeKind.DEFINES})}
    assert "app.py::Service.run" in method_ids
    callees = {s.name for s in graph.neighbors("app.py::Service.run", {EdgeKind.CALLS})}
    assert "top_level" in callees


def test_symbol_graph_entrypoints(tmp_path):
    result = ingest_path(FIXTURE)
    graph = build_graph(result, path=str(tmp_path))
    eps = graph.entrypoints()
    assert any(e.file == "app.py" for e in eps)


class _CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded = 0

    def embed(self, texts):
        self.embedded += len(texts)
        return super().embed(texts)


def _fresh_index(tmp_path):
    data_dir = tmp_path / "data"
    vector = ChromaVectorStore(path=str(data_dir / "chroma"), collection="test_idx")
    emb = _CountingEmbedder()
    idx = Indexer(emb, vector, data_dir=str(data_dir))
    return idx, emb, vector, data_dir


def test_incremental_reindex(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)

    idx, emb, vector, data_dir = _fresh_index(tmp_path)

    r1 = ingest_path(repo)
    s1 = idx.index(r1)
    assert s1.embedded_chunks == s1.total_chunks > 0
    first_count = vector.count()

    emb.embedded = 0
    r2 = ingest_path(repo)
    s2 = idx.index(r2)
    assert s2.embedded_chunks == 0
    assert emb.embedded == 0
    assert s2.skipped_files == len({f.path for f in r2.files})
    assert vector.count() == first_count

    (repo / "app.py").write_text(
        (repo / "app.py").read_text() + "\n\ndef added_fn():\n    return 99\n",
        encoding="utf-8",
    )
    emb.embedded = 0
    r3 = ingest_path(repo)
    s3 = idx.index(r3)
    assert s3.changed_files == 1
    assert 0 < s3.embedded_chunks < s3.total_chunks
    assert emb.embedded == s3.embedded_chunks


def test_embedding_model_mismatch_is_hard_error(tmp_path):
    data_dir = tmp_path / "data"
    vector = ChromaVectorStore(path=str(data_dir / "chroma"), collection="test_idx2")
    idx = Indexer(FakeEmbedder(model_id="model-A"), vector, data_dir=str(data_dir))
    idx.index(ingest_path(FIXTURE))

    other = Indexer(FakeEmbedder(model_id="model-B"), vector, data_dir=str(data_dir))
    with pytest.raises(EmbeddingModelMismatch):
        other.index(ingest_path(FIXTURE))


def test_manifest_records_pinned_model(tmp_path):
    data_dir = tmp_path / "data"
    vector = ChromaVectorStore(path=str(data_dir / "chroma"), collection="test_idx3")
    emb = FakeEmbedder(model_id="pinned-xyz")
    Indexer(emb, vector, data_dir=str(data_dir)).index(ingest_path(FIXTURE))
    m = Manifest.load(str(data_dir))
    assert m.embedding_model_id == "pinned-xyz"
    assert m.chunk_count > 0
    assert m.files
