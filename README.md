# CodeCartographer

An agentic, citation-grounded codebase knowledge-transfer assistant. It ingests
a repository (code + docs), builds a structure-aware index (AST-aware chunks, a
symbol graph, dense + sparse vectors), and answers natural-language questions
with inline citations to exact `file:line` locations, driven by a self-reflective
retrieval agent and a grounding-verification pass.

Ingestion, index and symbol graph, hybrid retrieval and rerank, grounded
synthesis with verified citations, the evaluation harness with real ablation
numbers ([RESULTS.md](RESULTS.md)), the self-reflective agent and onboarding, the
demo UI and `/metrics`, and prompt-injection and answer-cache hardening are all
in place. 84 tests pass.

## Why it's more than naive RAG

1. AST-aware ingestion: code is chunked on syntactic boundaries (functions,
   classes, methods) via tree-sitter, with a symbol graph (defs/refs/calls/imports)
   built alongside the vector index.
2. Hybrid and agentic retrieval: dense embeddings + BM25 + symbol-graph
   traversal, reranked, then driven by a plan, retrieve, reflect, re-query loop.
3. Grounded synthesis: every claim cites retrieved chunks; a verification pass
   rejects or repairs any citation that doesn't support its claim.

## Architecture

```
Ingest:  clone -> filter -> tree-sitter parse -> AST chunk -> symbol graph
                                    -> local embeddings -> Vector DB / BM25 / Graph
Query:   route -> plan -> hybrid retrieve -> rerank -> reflect (gaps?) --,
                                    ^__________ re-query _________________|
                    -> grounded synthesis -> citation verification -> answer + cites
```

`retrieve/`, `agent/`, and `generate/` depend on `index/` and `llm/` only through
interfaces, so no concrete DB or Groq HTTP leaks across those boundaries.

## Tech stack

Python 3.11+, Groq (`llama-3.3-70b` synthesis, `llama-3.1-8b` routing), local
`sentence-transformers` embeddings + `bge-reranker`, tree-sitter, BM25, Chroma
(dev) / Qdrant (demo), FastAPI, Next.js.

No paid APIs beyond Groq's free tier.

## Quick start (dev)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn src.api.app:app --reload
curl localhost:8000/healthz
```

Install `.[ml,parse,retrieval]` for embeddings, tree-sitter, and stores.

## One-command demo (Docker)

```bash
GROQ_API_KEY=sk-... docker-compose up
```

## Tests

```bash
pytest
```

## Layout

```
src/common/    config, logging, types, metrics
src/llm/       Groq client (routing, backoff, token accounting, cache) + interface
src/ingest/    git, filters, tree-sitter chunker, symbol extractor
src/index/     embedder, vector/keyword stores, symbol graph
src/retrieve/  hybrid retriever, RRF, reranker, graph expansion, budgeter
src/agent/     router, planner, self-reflective loop
src/generate/  grounded synthesis, citation verifier, onboarding
src/api/       FastAPI app, SSE, /metrics
eval/          gold datasets, retrieval + RAGAS-style + agent metrics
```
