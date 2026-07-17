"""Retrieval eval runner + ablation ladder.

Runs each ablation (dense-only -> +BM25 -> +rerank -> +graph) over the gold set
and reports hit-rate/precision/recall/MRR/nDCG per stage, proving each component
earns its place. Writes markdown + CSV and enforces a regression gate.

    python -m eval.runners.retrieval --repo sample_repo --k 8 --min-hit-rate 0.8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eval.datasets.schema import DATASETS_DIR, GoldSet
from eval.harness import ABLATIONS, EvalIndex
from eval.metrics.retrieval import aggregate, score_query
from eval.report import markdown_table, write_csv, write_markdown
from src.common.logging import get_logger
from src.common.types import TokenBudget

log = get_logger("eval.retrieval")

_RETRIEVAL_TYPES_EXCLUDED = {"insufficient", "injection"}


def run(repo: str, k: int, use_fake_models: bool = False, base_dir: str = ".data/eval") -> dict:
    gold = GoldSet.load(DATASETS_DIR / f"{repo}.json")
    scored_questions = [q for q in gold.questions if q.type not in _RETRIEVAL_TYPES_EXCLUDED]

    index = EvalIndex(gold, base_dir=base_dir, use_fake_models=use_fake_models)
    index.build(gold)
    budget = TokenBudget(max_context_tokens=6000, model="eval")

    results: dict[str, dict] = {}
    csv_rows: list[dict] = []
    for name, config in ABLATIONS:
        retr = index.retriever(config)
        per_query = []
        for q in scored_questions:
            res = retr.retrieve(q.question, budget)
            per_query.append(score_query(res.chunks, q.gold_locations, k))
        agg = aggregate(per_query).as_row()
        results[name] = agg
        csv_rows.append({"stage": name, **agg})
        log.info("eval.retrieval.stage", stage=name, **agg)

    report_name = f"{repo}_fake" if use_fake_models else repo
    _write_reports(report_name, k, results, csv_rows, len(scored_questions))
    return results


def _write_reports(repo: str, k: int, results: dict, csv_rows: list[dict], n: int) -> None:
    write_csv(f"retrieval_{repo}", csv_rows)
    headers = ["stage", f"hit@{k}", f"precision@{k}", f"recall@{k}", "MRR", f"nDCG@{k}"]
    rows = [
        [name, r["hit_rate"], r["precision"], r["recall"], r["mrr"], r["ndcg"]]
        for name, r in results.items()
    ]
    table = markdown_table(headers, rows)
    write_markdown(
        f"retrieval_{repo}",
        f"Retrieval ablation, {repo} (n={n}, k={k})",
        [
            ("Ablation ladder", table),
            (
                "Reading",
                "Each row adds one capability. Rising hit-rate/nDCG down the "
                "ladder is the evidence that BM25, cross-encoder rerank, and "
                "graph expansion each contribute.",
            ),
        ],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="sample_repo")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min-hit-rate", type=float, default=0.0, help="regression gate")
    ap.add_argument("--fake-models", action="store_true", help="offline fast run")
    args = ap.parse_args()

    results = run(args.repo, args.k, use_fake_models=args.fake_models)
    best = max(r["hit_rate"] for r in results.values())
    print(f"\nBest hit-rate@{args.k}: {best:.3f} (gate: {args.min_hit_rate})")
    print(f"Report: {Path('eval/reports') / ('retrieval_' + args.repo + '.md')}")

    if best < args.min_hit_rate:
        print("REGRESSION GATE FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
