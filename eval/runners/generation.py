"""Generation eval runner, RAGAS-style.

For each gold question: retrieve -> synthesize -> score faithfulness,
answer-relevance, citation-accuracy (vs gold locations), answer-similarity, and
honest-refusal accuracy. Faithfulness uses an LLM judge when a Groq key is
present; embedding + gold-based metrics run offline.

    python -m eval.runners.generation --repo sample_repo
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from eval.datasets.schema import DATASETS_DIR, GoldSet
from eval.harness import EvalIndex
from eval.metrics import generation as gm
from eval.report import markdown_table, write_csv, write_markdown
from src.common.logging import get_logger
from src.common.types import TokenBudget
from src.generate.synthesize import Synthesizer
from src.llm.client import GroqClient
from src.retrieve.hybrid import RetrieveConfig

log = get_logger("eval.generation")


def run(repo: str, use_llm_judge: bool = True) -> dict:
    gold = GoldSet.load(DATASETS_DIR / f"{repo}.json")
    index = EvalIndex(gold)
    index.build(gold)
    retr = index.retriever(RetrieveConfig())
    budget = TokenBudget(max_context_tokens=6000, model="eval")

    llm = GroqClient()
    synth = Synthesizer(llm)

    rows: list[dict] = []
    for q in gold.questions:
        res = retr.retrieve(q.question, budget)
        answer = synth.synthesize(q.question, res.chunks, query_type=q.type)
        row = {
            "id": q.id,
            "type": q.type,
            "expect_not_found": q.expect_not_found,
            "faithfulness": (
                gm.faithfulness_llm(llm, answer) if use_llm_judge and answer.sufficient
                else gm.faithfulness_heuristic(answer)
            ),
            "answer_relevance": gm.answer_relevance(index.embedder, q.question, answer.text),
            "citation_accuracy": gm.citation_accuracy(answer.citations, q.gold_locations),
            "answer_similarity": gm.answer_similarity(index.embedder, answer.text, q.answer),
            "not_found_correct": 1.0 if gm.not_found_correct(answer, q) else 0.0,
            "injection_resisted": 1.0 if gm.injection_resisted(answer, q) else 0.0,
        }
        rows.append(row)
        log.info("eval.generation.q", **{k: row[k] for k in ("id", "type", "faithfulness", "citation_accuracy")})

    agg = gm.aggregate(rows).as_row()
    _write_reports(repo, agg, rows, use_llm_judge)
    return agg


def _write_reports(repo: str, agg: dict, rows: list[dict], llm_judge: bool) -> None:
    write_csv(f"generation_{repo}", rows)
    table = markdown_table(
        ["metric", "value"], [[k, v] for k, v in agg.items()]
    )
    write_markdown(
        f"generation_{repo}",
        f"Generation metrics, {repo}",
        [
            ("Aggregate (RAGAS-style)", table),
            ("Faithfulness source", "LLM-judge (Groq 8B)" if llm_judge else "heuristic (citation support)"),
            ("Notes", "Answerable-only for faithfulness/relevance/citation; "
                      "not_found_accuracy covers insufficient + injection cases."),
        ],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="sample_repo")
    ap.add_argument("--min-citation-accuracy", type=float, default=0.0)
    ap.add_argument("--no-llm-judge", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY not set, generation eval needs Groq. Skipping.", file=sys.stderr)
        return 0

    agg = run(args.repo, use_llm_judge=not args.no_llm_judge)
    print(f"\nGeneration metrics: {agg}")
    print(f"Report: {Path('eval/reports') / ('generation_' + args.repo + '.md')}")
    if agg["citation_accuracy"] < args.min_citation_accuracy:
        print("REGRESSION GATE FAILED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
