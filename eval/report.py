"""Report generation: markdown + CSV under eval/reports/."""

from __future__ import annotations

import csv
from pathlib import Path

REPORTS_DIR = Path(__file__).parent / "reports"


def write_csv(name: str, rows: list[dict]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{name}.csv"
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def markdown_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_markdown(name: str, title: str, sections: list[tuple[str, str]]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{name}.md"
    body = [f"# {title}", ""]
    for heading, content in sections:
        body.append(f"## {heading}")
        body.append("")
        body.append(content)
        body.append("")
    path.write_text("\n".join(body), encoding="utf-8")
    return path
