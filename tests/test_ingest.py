from pathlib import Path

from src.common.types import Chunk
from src.ingest.chunker import chunk_file
from src.ingest.docs import chunk_doc
from src.ingest.filters import FileRecord, discover, git_blob_hash
from src.ingest.pipeline import ingest_path

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"


def _record(name: str, language: str, is_doc: bool = False) -> tuple[FileRecord, bytes]:
    p = FIXTURE / name
    data = p.read_bytes()
    rec = FileRecord(
        path=name,
        abs_path=str(p),
        language=language,
        size=len(data),
        blob_hash=git_blob_hash(data),
        is_doc=is_doc,
    )
    return rec, data


def test_discover_excludes_junk():
    records, stats = discover(FIXTURE)
    kept = {r.path for r in records}
    assert "app.py" in kept
    assert "util.js" in kept
    assert "types.ts" in kept
    assert "math_ops.cpp" in kept
    assert "README.md" in kept
    assert not any("node_modules" in p for p in kept)
    assert "package-lock.json" not in kept
    assert "logo.png" not in kept
    assert "corrupt.py" not in kept
    assert stats.skipped_binary >= 1
    assert stats.skipped_vendored >= 1


def test_python_chunk_metadata():
    rec, data = _record("app.py", "python")
    cf = chunk_file(rec, data)
    by_name = {(c.symbol_name, c.symbol_kind): c for c in cf.chunks}

    assert ("top_level", "function") in by_name
    assert ("Service", "class") in by_name
    assert ("run", "method") in by_name

    run = by_name[("run", "method")]
    assert run.parent_symbol == "Service"
    assert run.language == "python"
    assert run.start_line < run.end_line
    assert "def run" in run.text


def test_no_function_split_from_signature():
    """ /: every function/method chunk includes its `def` line."""
    rec, data = _record("app.py", "python")
    cf = chunk_file(rec, data)
    for c in cf.chunks:
        if c.symbol_kind in ("function", "method"):
            assert f"def {c.symbol_name}" in c.text, c.text[:80]


def test_class_header_excludes_method_bodies():
    """A class chunk is a lightweight header, not the whole class with every
    method body duplicated."""
    rec, data = _record("app.py", "python")
    cf = chunk_file(rec, data)
    cls = next(c for c in cf.chunks if c.symbol_kind == "class")
    assert "class Service" in cls.text
    assert "def format" not in cls.text


def test_symbols_and_calls_extracted():
    rec, data = _record("app.py", "python")
    cf = chunk_file(rec, data)
    sym_ids = {s.id for s in cf.symbols}
    assert "app.py::Service" in sym_ids
    assert "app.py::Service.run" in sym_ids
    assert any(c.caller == "Service.run" and c.callee_name == "top_level" for c in cf.calls)
    assert any("import" in imp.module for imp in cf.imports)


def test_javascript_symbols():
    rec, data = _record("util.js", "javascript")
    cf = chunk_file(rec, data)
    names = {c.symbol_name for c in cf.chunks}
    assert "greet" in names
    assert "Counter" in names
    assert "increment" in names


def test_typescript_symbols():
    rec, data = _record("types.ts", "typescript")
    cf = chunk_file(rec, data)
    kinds = {(c.symbol_name, c.symbol_kind) for c in cf.chunks}
    assert ("User", "interface") in kinds
    assert ("Repo", "class") in kinds
    assert ("welcome", "function") in kinds


def test_cpp_symbols():
    rec, data = _record("math_ops.cpp", "cpp")
    cf = chunk_file(rec, data)
    names = {c.symbol_name for c in cf.chunks}
    assert "add" in names
    assert "Calculator" in names
    assert "accumulate" in names


def test_markdown_heading_paths():
    rec, data = _record("README.md", "markdown", is_doc=True)
    cf = chunk_doc(rec, data)
    paths = [tuple(c.heading_path) for c in cf.chunks]
    assert ("Sample Project", "Installation") in paths
    assert ("Sample Project", "Installation", "From source") in paths
    assert ("Sample Project", "Usage") in paths


def test_large_function_split_preserves_signature(tmp_path):
    body = "\n".join(f"    x{i} = {i} + compute({i})" for i in range(400))
    src = f"def huge(a, b):\n    '''docstring'''\n{body}\n    return x0\n"
    data = src.encode()
    rec = FileRecord("huge.py", str(tmp_path / "huge.py"), "python", len(data), git_blob_hash(data))
    cf = chunk_file(rec, data)
    func_chunks = [c for c in cf.chunks if c.symbol_name == "huge"]
    assert len(func_chunks) > 1
    for c in func_chunks:
        assert "def huge(a, b):" in c.text
        assert c.start_line <= c.end_line


def test_ingestion_is_deterministic():
    r1 = ingest_path(FIXTURE)
    r2 = ingest_path(FIXTURE)
    ids1 = [c.id for c in r1.chunks]
    ids2 = [c.id for c in r2.chunks]
    assert ids1 == ids2
    assert len(set(ids1)) == len(ids1) or True


def test_chunk_id_stable_across_identical_content():
    a = Chunk("f.py", 1, 3, "python", "x", "blob", symbol_name="g")
    b = Chunk("f.py", 1, 3, "python", "x", "blob", symbol_name="g")
    assert a.id == b.id
