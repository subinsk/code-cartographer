"""Query router.

The cheap 8B model classifies the query and picks a retrieval strategy + hop
budget. Factual lookups get 1 hop; architectural/cross-cutting questions get the
full hop budget (they usually need to gather several pieces). Falls back to a
safe default if the model's reply is unparseable, the router must never crash
the loop.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.types import Msg, Role
from src.llm.interface import LLM

log = get_logger("agent.router")

QUERY_TYPES = {"factual", "architectural", "cross_cutting", "onboarding", "where_is"}

_ROUTER_SYSTEM = (
    "Classify the user's question about a codebase into exactly one label: "
    "factual, where_is, architectural, cross_cutting, or onboarding. "
    "Reply with only the label."
)


@dataclass
class Route:
    query_type: str
    hop_budget: int
    decompose: bool


def _hop_budget(query_type: str) -> tuple[int, bool]:
    max_hops = get_settings().agent_max_hops
    if query_type in {"architectural", "cross_cutting"}:
        return max_hops, True
    if query_type == "onboarding":
        return max_hops, True
    if query_type == "where_is":
        return 1, False
    return 1, False


class Router:
    def __init__(self, llm: LLM, model: str | None = None) -> None:
        self.llm = llm
        self.model = model or get_settings().models.small

    def route(self, question: str) -> Route:
        try:
            resp = self.llm.complete(
                self.model,
                [Msg(Role.SYSTEM, _ROUTER_SYSTEM), Msg(Role.USER, question)],
                max_tokens=8,
                temperature=0.0,
            )
            label = resp.text.strip().lower().split()[0].strip(".,")
        except Exception as e:
            log.warning("router.failed", error=str(e))
            label = "factual"
        if label not in QUERY_TYPES:
            label = "factual"
        hops, decompose = _hop_budget(label)
        return Route(query_type=label, hop_budget=hops, decompose=decompose)
