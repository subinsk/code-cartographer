"""Self-reflective retrieval loop.

route -> plan -> retrieve(sub-queries) -> reflect(gap?) -> re-query -> synthesize.

Guarantees:
* Terminates: bounded by the routed hop budget (<= agent_max_hops).
* No-progress detection: if a reflection's gap sub-query adds no NEW chunks, the
  loop stops rather than spinning (and burning quota).
* Fully traced: every sub-query, retrieved chunk id, and reflection decision is
  recorded and returned for the demo trace panel and debugging.

`reflection_enabled=False` collapses the loop to a single retrieve+synthesize,
which the agent-ablation eval uses to prove reflection earns its cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.agent.reflect import Planner, Reflector
from src.agent.router import Router
from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.metrics import AGENT_HOPS
from src.common.types import Chunk, TokenBudget
from src.generate.models import Answer
from src.generate.synthesize import Synthesizer
from src.llm.interface import LLM
from src.retrieve.retriever import Retriever

log = get_logger("agent.loop")


@dataclass
class AgentTrace:
    query_type: str = ""
    hop_budget: int = 0
    hops: int = 0
    steps: list[dict] = field(default_factory=list)
    stop_reason: str = ""
    retrieved_chunk_ids: list[str] = field(default_factory=list)


class AgentLoop:
    def __init__(
        self,
        llm: LLM,
        retriever: Retriever,
        synthesizer: Synthesizer,
        reflection_enabled: bool = True,
    ) -> None:
        self.router = Router(llm)
        self.planner = Planner(llm)
        self.reflector = Reflector(llm)
        self.retriever = retriever
        self.synthesizer = synthesizer
        self.reflection_enabled = reflection_enabled

    def run(self, question: str, budget: TokenBudget | None = None) -> Answer:
        settings = get_settings()
        budget = budget or TokenBudget(
            max_context_tokens=settings.budgets.large_context_tokens,
            model=settings.models.large,
        )
        trace = AgentTrace()

        route = self.router.route(question)
        trace.query_type = route.query_type
        trace.hop_budget = route.hop_budget if self.reflection_enabled else 1

        collected: dict[str, Chunk] = {}

        sub_queries = (
            self.planner.plan(question, route.decompose)
            if self.reflection_enabled
            else [question]
        )
        for sq in sub_queries:
            self._retrieve_into(sq, budget, collected, trace, kind="plan")

        if self.reflection_enabled:
            while trace.hops < trace.hop_budget:
                reflection = self.reflector.reflect(question, list(collected.values()))
                if reflection.sufficient:
                    trace.stop_reason = "sufficient"
                    break
                if not reflection.gap_query:
                    trace.stop_reason = "no_gap_query"
                    break
                before = len(collected)
                self._retrieve_into(reflection.gap_query, budget, collected, trace, kind="reflect")
                trace.hops += 1
                if len(collected) == before:
                    trace.stop_reason = "no_progress"
                    break
            else:
                trace.stop_reason = "hop_cap"
        else:
            trace.stop_reason = "reflection_disabled"

        AGENT_HOPS.observe(trace.hops)
        trace.retrieved_chunk_ids = list(collected.keys())

        final_chunks = self._budget_trim(list(collected.values()), budget)
        answer = self.synthesizer.synthesize(question, final_chunks, query_type=route.query_type)
        answer.trace = {**answer.trace, "agent": _trace_dict(trace)}
        log.info("agent.done", query_type=trace.query_type, hops=trace.hops, stop=trace.stop_reason)
        return answer

    def _retrieve_into(self, query, budget, collected, trace, kind):
        result = self.retriever.retrieve(query, budget)
        new_ids = []
        for c in result.chunks:
            if c.id not in collected:
                collected[c.id] = c
                new_ids.append(c.id)
        trace.steps.append(
            {"kind": kind, "query": query, "retrieved": len(result.chunks), "new": len(new_ids)}
        )

    @staticmethod
    def _budget_trim(chunks: list[Chunk], budget: TokenBudget) -> list[Chunk]:
        from src.common.types import Hit
        from src.retrieve.budgeter import select_within_budget

        hits = [Hit(chunk=c, score=1.0, source="agent") for c in chunks]
        return [h.chunk for h in select_within_budget(hits, budget)]


def _trace_dict(t: AgentTrace) -> dict:
    return {
        "query_type": t.query_type,
        "hop_budget": t.hop_budget,
        "hops": t.hops,
        "stop_reason": t.stop_reason,
        "steps": t.steps,
        "retrieved_chunk_ids": t.retrieved_chunk_ids,
    }
