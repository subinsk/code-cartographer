"""Reciprocal Rank Fusion (Cormack et al.) for hybrid merge.

RRF combines ranked lists without needing comparable scores across retrievers
(dense cosine vs BM25 magnitudes aren't comparable). Score of a doc = sum over
lists of 1/(k + rank). Robust and parameter-light.
"""

from __future__ import annotations

from src.common.types import Hit

RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[Hit]], k: int = RRF_K, top_n: int | None = None
) -> list[Hit]:
    scores: dict[str, float] = {}
    best_hit: dict[str, Hit] = {}
    sources: dict[str, set[str]] = {}

    for hits in ranked_lists:
        for rank, hit in enumerate(hits):
            cid = hit.chunk.id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
            sources.setdefault(cid, set()).add(hit.source)
            if cid not in best_hit or len(hit.chunk.text) > len(best_hit[cid].chunk.text):
                best_hit[cid] = hit

    fused: list[Hit] = []
    for cid, score in scores.items():
        h = best_hit[cid]
        fused.append(Hit(chunk=h.chunk, score=score, source="+".join(sorted(sources[cid]))))
    fused.sort(key=lambda h: h.score, reverse=True)
    return fused[:top_n] if top_n else fused
