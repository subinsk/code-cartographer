"""Onboarding learning-path generator.

Given a role/goal, produce an ORDERED reading path derived from the symbol graph:
start at entrypoints, follow call chains, and surface the modules a newcomer
should read first, each step carrying a `file:line` citation and a one-line
"why". The ordering is graph-driven (deterministic, grounded); an optional LLM
pass can enrich the per-step rationale, but citations always come from the graph
so the path can't cite something that doesn't exist.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

from src.common.logging import get_logger
from src.common.types import EdgeKind, Symbol
from src.index.symbol_graph import SymbolGraph

log = get_logger("generate.onboarding")

_MAX_STEPS = 12


@dataclass
class OnboardingStep:
    order: int
    symbol_id: str
    name: str
    kind: str
    citation: str
    why: str


@dataclass
class OnboardingPath:
    role_or_goal: str
    steps: list[OnboardingStep] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "role_or_goal": self.role_or_goal,
            "note": self.note,
            "steps": [asdict(s) for s in self.steps],
        }


def _citation(sym: Symbol) -> str:
    return f"{sym.file}:{sym.start_line}-{sym.end_line}"


def _why(sym: Symbol, order: int) -> str:
    if order == 0:
        return f"Entry point, start here to see how {sym.file} is wired up."
    kind = sym.kind
    if kind == "class":
        return f"Core type `{sym.name}`; read its shape before its methods."
    if kind in {"function", "method"}:
        return f"`{sym.name}` is reached from the entry path; read it to follow the flow."
    if kind == "module":
        return f"Module-level setup in {sym.file}."
    return f"Referenced from the entry path ({kind})."


class OnboardingGenerator:
    def __init__(self, graph: SymbolGraph) -> None:
        self.graph = graph

    def generate(self, role_or_goal: str, max_steps: int = _MAX_STEPS) -> OnboardingPath:
        seeds = self.graph.entrypoints()
        seeds = sorted(seeds, key=lambda s: (s.file, s.start_line))

        path = OnboardingPath(role_or_goal=role_or_goal)
        if not seeds:
            path.note = "No entrypoints detected; repo may lack main/app/index files."
            return path

        visited: set[str] = set()
        queue: deque[str] = deque(s.id for s in seeds)
        order = 0
        while queue and order < max_steps:
            sym_id = queue.popleft()
            if sym_id in visited:
                continue
            visited.add(sym_id)
            sym = self.graph.get(sym_id)
            if sym is None:
                continue
            path.steps.append(
                OnboardingStep(
                    order=order,
                    symbol_id=sym.id,
                    name=sym.name,
                    kind=sym.kind,
                    citation=_citation(sym),
                    why=_why(sym, order),
                )
            )
            order += 1
            for nb in self.graph.neighbors(sym_id, {EdgeKind.CALLS, EdgeKind.DEFINES}):
                if nb.id not in visited:
                    queue.append(nb.id)

        path.note = (
            f"Reading path for: {role_or_goal}. {len(path.steps)} stops from "
            f"{len(seeds)} entrypoint(s), following call/definition edges."
        )
        return path
