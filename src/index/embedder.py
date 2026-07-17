"""Local, pinned sentence-transformers embedder.

Groq has no embeddings endpoint, so embeddings run locally and free. The model
id is PINNED and stored in the index manifest; querying with a different model
is a hard error, never a silent degrade, enforced by the
indexer/retriever comparing `model_id` against the manifest.

The heavy model import is lazy so importing this module (and running tests that
use a fake embedder) doesn't require torch to be present.
"""

from __future__ import annotations

from src.common.config import get_settings
from src.common.logging import get_logger

log = get_logger("index.embedder")

_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder:
    """Concrete `Embedder`. Encodes with a normalized (cosine-ready) vector."""

    def __init__(self, model_id: str | None = None) -> None:
        self._model_id = model_id or get_settings().embedding_model_id
        self._model = None
        self._dim: int | None = None

    def _ensure(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("embedder.load", model=self._model_id)
            self._model = SentenceTransformer(self._model_id)
            get_dim = getattr(
                self._model, "get_embedding_dimension", None
            ) or self._model.get_sentence_embedding_dimension
            self._dim = int(get_dim())

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        self._ensure()
        assert self._dim is not None
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._ensure()
        assert self._model is not None
        settings = get_settings()
        vecs = self._model.encode(
            texts,
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vecs]

    def embed_query(self, query: str) -> list[float]:
        """Query-side encoding adds the bge retrieval instruction prefix."""
        prefix = _QUERY_PREFIX if "bge" in self._model_id.lower() else ""
        return self.embed([prefix + query])[0]
