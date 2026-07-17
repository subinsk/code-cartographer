"""Planner + reflection.

Planner: optionally decompose a complex question into sub-queries.
Reflection: given the question and the context gathered so far, judge whether it
is sufficient to answer WITH CITATIONS, or emit ONE targeted gap sub-query. This
is the self-reflective ("#29") DNA. Both are 8B calls with heuristic fallbacks so
the loop is robust when the model misbehaves.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.types import Chunk, Msg, Role
from src.llm.interface import LLM

log = get_logger("agent.reflect")

_PLAN_SYSTEM = (
    "Break the user's codebase question into 1-3 focused sub-queries, each on its "
    "own line, no numbering. If it's already atomic, return it unchanged."
)

_REFLECT_SYSTEM = (
    "You decide if the provided CONTEXT is enough to answer the QUESTION with "
    "file:line citations. Reply exactly 'SUFFICIENT' if yes. If not, reply "
    "'GAP: <a single specific sub-query for the missing piece>'. Be strict but "
    "do not demand more than needed."
)


@dataclass
class Reflection:
    sufficient: bool
    gap_query: str | None = None


class Planner:
    def __init__(self, llm: LLM, model: str | None = None) -> None:
        self.llm = llm
        self.model = model or get_settings().models.small

    def plan(self, question: str, decompose: bool) -> list[str]:
        if not decompose:
            return [question]
        try:
            resp = self.llm.complete(
                self.model,
                [Msg(Role.SYSTEM, _PLAN_SYSTEM), Msg(Role.USER, question)],
                max_tokens=200,
                temperature=0.0,
            )
            subs = [ln.strip("-* \t") for ln in resp.text.splitlines() if ln.strip()]
            subs = [s for s in subs if len(s) > 3][:3]
            return subs or [question]
        except Exception as e:
            log.warning("planner.failed", error=str(e))
            return [question]


class Reflector:
    def __init__(self, llm: LLM, model: str | None = None) -> None:
        self.llm = llm
        self.model = model or get_settings().models.small

    def reflect(self, question: str, context: list[Chunk]) -> Reflection:
        if not context:
            return Reflection(sufficient=False, gap_query=question)
        context_text = "\n\n".join(
            f"[{c.file}:{c.start_line}-{c.end_line}]\n{c.text}" for c in context[:12]
        )
        try:
            resp = self.llm.complete(
                self.model,
                [
                    Msg(Role.SYSTEM, _REFLECT_SYSTEM),
                    Msg(Role.CONTEXT, context_text),
                    Msg(Role.USER, f"QUESTION: {question}"),
                ],
                max_tokens=64,
                temperature=0.0,
            )
            text = resp.text.strip()
        except Exception as e:
            log.warning("reflector.failed", error=str(e))
            return Reflection(sufficient=True)

        if text.upper().startswith("SUFFICIENT"):
            return Reflection(sufficient=True)
        if text.upper().startswith("GAP:"):
            gap = text[4:].strip()
            return Reflection(sufficient=False, gap_query=gap or None)
        return Reflection(sufficient=True)
