"""Agent ablation: reflection ON vs OFF.

Proves the self-reflective loop earns its cost: compares citation-accuracy,
answer-similarity, honest-refusal accuracy, average hops, and token cost with vs
without reflection over the gold set. Requires a Groq key (it synthesizes real
answers).

    python -m eval.runners.agent_ablation --repo sample_repo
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
from src.agent.loop import AgentLoop
from src.common.logging import get_logger
from src.common.types import TokenBudget
from src.generate.synthesize import Synthesizer
from src.llm.client import GroqClient
from src.retrieve.hybrid import RetrieveConfig

log = get_logger("eval.agent_ablation")


def _run_condition(gold, index, llm, reflection: bool) -> dict:
    retr = index.retriever(RetrieveConfig())
    agent = AgentLoop(llm, retr, Synthesizer(llm), reflection_enabled=reflection)
    budget = TokenBudget(max_context_tokens=6000, model="eval")

    cit_acc, sim, refusal, hops, tokens = [], [], [], [], []
    for q in gold.questions:
        ans = agent.run(q.question, budget)
        agent_trace = ans.trace.get("agent", {})
        cit_acc.append(gm.citation_accuracy(ans.citations, q.gold_locations) if not q.expect_not_found else 0.0)
        sim.append(gm.answer_similarity(index.embedder, ans.text, q.answer))
        refusal.append(1.0 if gm.not_found_correct(ans, q) else 0.0)
        hops.append(agent_trace.get("hops", 0))
        tokens.append(ans.trace.get("tokens", {}).get("total_tokens", 0))

    answerable = [q for q in gold.questions if not q.expect_not_found]
    n_ans = len(answerable) or 1
    cit_answerable = [c for c, q in zip(cit_acc, gold.questions, strict=True) if not q.expect_not_found]
    return {
        "reflection": reflection,
        "citation_accuracy": round(sum(cit_answerable) / n_ans, 4),
        "answer_similarity": round(sum(sim) / len(sim), 4),
        "not_found_accuracy": round(sum(refusal) / len(refusal), 4),
        "avg_hops": round(sum(hops) / len(hops), 3),
        "avg_tokens": round(sum(tokens) / len(tokens), 1),
    }


def run(repo: str) -> list[dict]:
    gold = GoldSet.load(DATASETS_DIR / f"{repo}.json")
    index = EvalIndex(gold)
    index.build(gold)
    llm = GroqClient()

    rows = [_run_condition(gold, index, llm, r) for r in (False, True)]
    write_csv(f"agent_ablation_{repo}", rows)
    write_markdown(
        f"agent_ablation_{repo}",
        f"Agent ablation (reflection on/off), {repo}",
        [
            ("Comparison", markdown_table(
                ["reflection", "citation_acc", "answer_sim", "not_found_acc", "avg_hops", "avg_tokens"],
                [[r["reflection"], r["citation_accuracy"], r["answer_similarity"],
                  r["not_found_accuracy"], r["avg_hops"], r["avg_tokens"]] for r in rows],
            )),
            ("Reading", "Reflection should improve accuracy/faithfulness at the "
                        "cost of extra hops+tokens. If it doesn't, it isn't earning "
                        "its cost on this repo."),
        ],
    )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="sample_repo")
    args = ap.parse_args()
    if not os.environ.get("GROQ_API_KEY"):
        print("GROQ_API_KEY not set, agent ablation needs Groq. Skipping.", file=sys.stderr)
        return 0
    rows = run(args.repo)
    for r in rows:
        print(r)
    print(f"Report: {Path('eval/reports') / ('agent_ablation_' + args.repo + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
