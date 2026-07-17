"""Retrieval metrics against ground-truth locations.

A retrieved chunk "hits" a gold location if it's in the same file and their line
spans overlap. From the per-query relevance vector we compute hit-rate@k,
precision@k, recall@k, MRR, and nDCG@k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from eval.datasets.schema import GoldLocation
from src.common.types import Chunk


def _is_relevant(chunk: Chunk, golds: list[GoldLocation]) -> bool:
    return any(g.overlaps(chunk.file, chunk.start_line, chunk.end_line) for g in golds)


def relevance_vector(chunks: list[Chunk], golds: list[GoldLocation]) -> list[int]:
    return [1 if _is_relevant(c, golds) else 0 for c in chunks]


def hit_rate_at_k(rel: list[int], k: int) -> float:
    return 1.0 if any(rel[:k]) else 0.0


def precision_at_k(rel: list[int], k: int) -> float:
    top = rel[:k]
    return sum(top) / len(top) if top else 0.0


def recall_at_k(rel: list[int], k: int, n_gold: int) -> float:
    if n_gold <= 0:
        return 1.0
    found = min(sum(rel[:k]), n_gold)
    return found / n_gold


def mrr(rel: list[int]) -> float:
    for i, r in enumerate(rel, start=1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(rel: list[int], k: int) -> float:
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:k]))
    ideal = sorted(rel, reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


@dataclass
class RetrievalScore:
    hit_rate: float
    precision: float
    recall: float
    mrr: float
    ndcg: float
    n: int

    def as_row(self) -> dict:
        return {
            "hit_rate": round(self.hit_rate, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "mrr": round(self.mrr, 4),
            "ndcg": round(self.ndcg, 4),
            "n": self.n,
        }


def aggregate(per_query: list[dict]) -> RetrievalScore:
    n = len(per_query) or 1
    return RetrievalScore(
        hit_rate=sum(q["hit_rate"] for q in per_query) / n,
        precision=sum(q["precision"] for q in per_query) / n,
        recall=sum(q["recall"] for q in per_query) / n,
        mrr=sum(q["mrr"] for q in per_query) / n,
        ndcg=sum(q["ndcg"] for q in per_query) / n,
        n=len(per_query),
    )


def score_query(chunks: list[Chunk], golds: list[GoldLocation], k: int) -> dict:
    rel = relevance_vector(chunks, golds)
    return {
        "hit_rate": hit_rate_at_k(rel, k),
        "precision": precision_at_k(rel, k),
        "recall": recall_at_k(rel, k, len(golds)),
        "mrr": mrr(rel),
        "ndcg": ndcg_at_k(rel, k),
    }
