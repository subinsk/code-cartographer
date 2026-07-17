"""Symbol graph (`SymbolGraph`) backed by networkx.

Nodes = symbols; edges = defines / imports / calls / references. Powers
graph-expansion retrieval (pull callers/callees) and onboarding paths. Cross-file
call resolution is a documented best-effort heuristic (name + same-file
preference), not a full type resolver. Persisted via pickle.
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.types import EdgeKind, Symbol
from src.ingest.models import IngestResult

log = get_logger("index.graph")

_ENTRYPOINT_FILE_STEMS = {"main", "index", "app", "__main__", "cli", "server"}
_ENTRYPOINT_NAMES = {"main", "__main__"}


class NetworkxSymbolGraph:
    def __init__(self, path: str | None = None) -> None:
        import networkx as nx

        settings = get_settings()
        self._path = Path(path or settings.data_dir) / "symbol_graph.pkl"
        self._nx = nx
        self._g = nx.MultiDiGraph()
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            self._g = pickle.loads(self._path.read_bytes())

    def save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_bytes(pickle.dumps(self._g))

    def add_symbol(self, sym: Symbol) -> None:
        self._g.add_node(
            sym.id,
            name=sym.name,
            kind=sym.kind,
            file=sym.file,
            start_line=sym.start_line,
            end_line=sym.end_line,
            parent=sym.parent,
        )

    def add_edge(self, src: str, dst: str, kind: EdgeKind) -> None:
        self._g.add_edge(src, dst, key=kind.value, kind=kind.value)

    def get(self, symbol_id: str) -> Symbol | None:
        if symbol_id not in self._g:
            return None
        d = self._g.nodes[symbol_id]
        if "name" not in d:
            return None
        return Symbol(
            id=symbol_id, name=d["name"], kind=d["kind"], file=d["file"],
            start_line=d["start_line"], end_line=d["end_line"], parent=d.get("parent"),
        )

    def neighbors(self, symbol_id: str, kinds: set[EdgeKind]) -> list[Symbol]:
        if symbol_id not in self._g:
            return []
        wanted = {k.value for k in kinds}
        seen: set[str] = set()
        out: list[Symbol] = []
        for _, dst, data in self._g.out_edges(symbol_id, data=True):
            if data.get("kind") in wanted and dst not in seen:
                seen.add(dst)
                s = self.get(dst)
                if s:
                    out.append(s)
        for src, _, data in self._g.in_edges(symbol_id, data=True):
            if data.get("kind") in wanted and src not in seen:
                seen.add(src)
                s = self.get(src)
                if s:
                    out.append(s)
        return out

    def entrypoints(self) -> list[Symbol]:
        results: list[Symbol] = []
        for node_id, d in self._g.nodes(data=True):
            if "name" not in d:
                continue
            stem = Path(d["file"]).stem.lower()
            if d["name"] in _ENTRYPOINT_NAMES or stem in _ENTRYPOINT_FILE_STEMS:
                s = self.get(node_id)
                if s:
                    results.append(s)
        return results

    def count(self) -> int:
        return self._g.number_of_nodes()

    def remove_file(self, path: str) -> None:
        doomed = [n for n, d in self._g.nodes(data=True) if d.get("file") == path]
        self._g.remove_nodes_from(doomed)


def build_graph(result: IngestResult, path: str | None = None) -> NetworkxSymbolGraph:
    """Rebuild the whole graph from an IngestResult. Cheap relative to embedding,
    so we rebuild rather than mutate incrementally (keeps it always-consistent)."""
    graph = NetworkxSymbolGraph(path=path)
    graph._g = graph._nx.MultiDiGraph()

    by_name: dict[str, list[Symbol]] = defaultdict(list)
    for f in result.files:
        for sym in f.symbols:
            graph.add_symbol(sym)
            by_name[sym.name].append(sym)

    for f in result.files:
        for sym in f.symbols:
            if sym.parent and sym.parent in graph._g:
                graph.add_edge(sym.parent, sym.id, EdgeKind.DEFINES)
        for call in f.calls:
            caller_id = Symbol.make_id(call.file, call.caller)
            if caller_id not in graph._g:
                continue
            candidates = by_name.get(call.callee_name, [])
            if not candidates:
                continue
            same_file = [c for c in candidates if c.file == call.file]
            target = (same_file or candidates)[0]
            graph.add_edge(caller_id, target.id, EdgeKind.CALLS)

    graph.save()
    log.info("graph.built", nodes=graph._g.number_of_nodes(), edges=graph._g.number_of_edges())
    return graph
