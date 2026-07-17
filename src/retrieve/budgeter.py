"""Context budgeter.

Selects the highest-value reranked chunks that fit a per-model token budget,
deduplicates near-identical chunks, and orders the survivors to mitigate
"lost in the middle" (Liu et al.), highest-relevance chunks at the EDGES of the
context, weakest buried in the middle. More context is not better context.
"""

from __future__ import annotations

from src.common.config import get_settings
from src.common.types import Hit, TokenBudget
from src.llm.tokens import estimate_tokens


def _text_key(hit: Hit) -> str:
    return " ".join(hit.chunk.text.split())


def select_within_budget(hits: list[Hit], budget: TokenBudget) -> list[Hit]:
    """Pick top-scoring, non-duplicate hits until the token budget is exhausted,
    then order them for lost-in-the-middle mitigation."""
    settings = get_settings()
    available = budget.max_context_tokens - (
        settings.budgets.answer_reserve_tokens + settings.budgets.system_reserve_tokens
    )

    chosen: list[Hit] = []
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    used = 0

    for hit in sorted(hits, key=lambda h: h.score, reverse=True):
        if hit.chunk.id in seen_ids:
            continue
        tkey = _text_key(hit)
        if tkey in seen_text:
            continue
        cost = estimate_tokens(hit.chunk.text) + 16
        if used + cost > available:
            continue
        chosen.append(hit)
        seen_ids.add(hit.chunk.id)
        seen_text.add(tkey)
        used += cost

    return _order_for_lost_in_middle(chosen)


def _order_for_lost_in_middle(hits: list[Hit]) -> list[Hit]:
    """Interleave so the best items sit at both EDGES and the weakest in the
    middle. Input is best-first; output reads [r0, r2, r4, …, r5, r3, r1] so the
    top two ranks (r0, r1) land at the start and end respectively."""
    left: list[Hit] = []
    right: list[Hit] = []
    for i, hit in enumerate(hits):
        (left if i % 2 == 0 else right).append(hit)
    return left + right[::-1]
