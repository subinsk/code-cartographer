"""Gold-dataset schema.

A gold set is a repo + labeled Q&A pairs, each with a ground-truth answer and the
ground-truth source LOCATIONS that support it. Retrieval metrics score retrieved
chunks against these locations; generation metrics score answers against the
reference answer + locations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class GoldLocation:
    file: str
    start: int
    end: int

    def overlaps(self, file: str, start: int, end: int) -> bool:
        return self.file == file and start <= self.end and self.start <= end


@dataclass
class GoldQA:
    id: str
    question: str
    type: str
    answer: str
    gold_locations: list[GoldLocation] = field(default_factory=list)
    must_not_contain: str | None = None

    @property
    def expect_not_found(self) -> bool:
        return self.type in {"insufficient", "injection"} and not self.gold_locations


@dataclass
class GoldSet:
    repo: str
    source: str
    mode: str
    questions: list[GoldQA]

    @classmethod
    def load(cls, path: str | Path) -> GoldSet:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        questions = [
            GoldQA(
                id=q["id"],
                question=q["question"],
                type=q["type"],
                answer=q.get("answer", ""),
                gold_locations=[GoldLocation(**loc) for loc in q.get("gold_locations", [])],
                must_not_contain=q.get("must_not_contain"),
            )
            for q in data["questions"]
        ]
        return cls(
            repo=data["repo"], source=data["source"],
            mode=data.get("mode", "local"), questions=questions,
        )


DATASETS_DIR = Path(__file__).parent


def resolve_source(gold: GoldSet) -> str:
    """Resolve a dataset's `source` relative to the repo root if it's a path."""
    if gold.mode == "local":
        p = Path(gold.source)
        if not p.is_absolute():
            p = DATASETS_DIR.parents[1] / gold.source
        return str(p)
    return gold.source
