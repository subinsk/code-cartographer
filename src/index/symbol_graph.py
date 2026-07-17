"""SymbolGraph interface.

Nodes = symbols/files, edges = defines/imports/calls/references. Powers
graph-expansion retrieval and onboarding paths. Backed by networkx.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.common.types import EdgeKind, Symbol


@runtime_checkable
class SymbolGraph(Protocol):
    def add_symbol(self, sym: Symbol) -> None: ...

    def add_edge(self, src: str, dst: str, kind: EdgeKind) -> None: ...

    def neighbors(self, symbol_id: str, kinds: set[EdgeKind]) -> list[Symbol]: ...

    def entrypoints(self) -> list[Symbol]: ...

    def get(self, symbol_id: str) -> Symbol | None: ...
