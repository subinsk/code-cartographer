"""BM25 sparse `KeywordStore`.

Dense retrieval misses exact identifiers; BM25 over chunk text + symbol names
catches them. Persisted as a pickle of the chunk list + token corpus; the
in-memory BM25 index is rebuilt on load or whenever the corpus changes (cheap
relative to embedding). rank_bm25 is imported lazily.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from src.common.config import get_settings
from src.common.logging import get_logger
from src.common.types import Chunk, Hit
from src.index._serde import chunk_to_metadata, metadata_to_chunk
from src.index.tokenize import tokenize

log = get_logger("index.bm25")


class BM25KeywordStore:
    def __init__(self, path: str | None = None) -> None:
        settings = get_settings()
        self._path = Path(path or settings.data_dir) / "bm25.pkl"
        self._metas: list[dict] = []
        self._texts: list[str] = []
        self._corpus: list[list[str]] = []
        self._bm25 = None
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            data = pickle.loads(self._path.read_bytes())
            self._metas = data["metas"]
            self._texts = data["texts"]
            self._corpus = data["corpus"]
            self._rebuild()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_bytes(
            pickle.dumps(
                {"metas": self._metas, "texts": self._texts, "corpus": self._corpus}
            )
        )

    def _rebuild(self) -> None:
        if self._corpus:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self._corpus)
        else:
            self._bm25 = None

    def index(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            doc = f"{c.symbol_name or ''} {c.parent_symbol or ''}\n{c.text}"
            self._metas.append(chunk_to_metadata(c))
            self._texts.append(c.text)
            self._corpus.append(tokenize(doc))
        self._rebuild()
        self._save()

    def search(self, query: str, k: int) -> list[Hit]:
        if self._bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        scores = self._bm25.get_scores(q_tokens)
        candidates = [i for i in range(len(scores)) if q_set & set(self._corpus[i])]
        candidates.sort(key=lambda i: scores[i], reverse=True)
        hits: list[Hit] = []
        for i in candidates[:k]:
            chunk = metadata_to_chunk(self._metas[i], self._texts[i])
            hits.append(Hit(chunk=chunk, score=float(scores[i]), source="bm25"))
        return hits

    def delete_by_file(self, path: str) -> None:
        keep = [i for i, m in enumerate(self._metas) if m.get("file") != path]
        self._metas = [self._metas[i] for i in keep]
        self._texts = [self._texts[i] for i in keep]
        self._corpus = [self._corpus[i] for i in keep]
        self._rebuild()
        self._save()

    def count(self) -> int:
        return len(self._metas)

    def chunks_for_symbol(self, file: str, name: str) -> list[Chunk]:
        """Fetch chunk(s) for a symbol by (file, bare name), used by graph
        expansion to materialize a neighbor symbol's code as context."""
        out: list[Chunk] = []
        for meta, text in zip(self._metas, self._texts, strict=True):
            if meta.get("file") == file and meta.get("symbol_name") == name:
                out.append(metadata_to_chunk(meta, text))
        return out
