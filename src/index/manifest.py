"""Index manifest: the source of truth for embedding-model consistency and
incremental re-index.

Stores the PINNED embedding model id used to build the index and the blob hash
of every indexed file. On re-ingest we diff by blob hash to re-embed only what
changed; a query/embedder whose model id differs from the manifest is a hard
error.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.common.config import get_settings


class EmbeddingModelMismatch(RuntimeError):
    """Raised when the embedder's model id differs from the indexed manifest."""


@dataclass
class Manifest:
    embedding_model_id: str = ""
    embedding_dim: int = 0
    files: dict[str, str] = field(default_factory=dict)
    chunk_count: int = 0
    symbol_count: int = 0
    repo_root: str = ""

    @classmethod
    def load(cls, path: str | None = None) -> Manifest:
        p = _manifest_path(path)
        if not p.exists():
            return cls()
        return cls(**json.loads(p.read_text(encoding="utf-8")))

    def save(self, path: str | None = None) -> None:
        p = _manifest_path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def assert_model(self, model_id: str) -> None:
        if self.embedding_model_id and self.embedding_model_id != model_id:
            raise EmbeddingModelMismatch(
                f"Index built with embedding model '{self.embedding_model_id}' "
                f"but query/embedder uses '{model_id}'. Re-index or restore the "
                "pinned model, mixing embedding models corrupts retrieval."
            )


def _manifest_path(path: str | None) -> Path:
    base = path or get_settings().data_dir
    return Path(base) / "manifest.json"
