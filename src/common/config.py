"""Central configuration.

All tunables live here (or in env / .env) so components never hard-code
Groq model names, token budgets, or store locations. Loaded once and injected.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GroqModels(BaseSettings):
    """Model routing. The 8B model handles high-frequency, low-stakes calls
    (routing, reflection, rerank-assist) to stay under free-tier rate limits;
    the 70B model handles synthesis and hard reasoning."""

    large: str = "llama-3.3-70b-versatile"
    small: str = "llama-3.1-8b-instant"


class TokenBudgets(BaseSettings):
    """Per-model context ceilings used by the ContextBudgeter.

    These are conservative defaults; confirm against current Groq free-tier
    limits (they change) before a load test. Kept in config, never inlined.
    """

    large_context_tokens: int = 8000
    small_context_tokens: int = 6000
    answer_reserve_tokens: int = 1500
    system_reserve_tokens: int = 800


class Settings(BaseSettings):
    """Top-level application settings, sourced from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="CC_",
        extra="ignore",
        populate_by_name=True,
    )

    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_timeout_s: float = 60.0
    groq_max_retries: int = 5
    models: GroqModels = Field(default_factory=GroqModels)
    budgets: TokenBudgets = Field(default_factory=TokenBudgets)

    llm_cache_enabled: bool = True
    llm_cache_dir: str = ".cache/llm"

    embedding_model_id: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 32

    reranker_model_id: str = "BAAI/bge-reranker-base"

    vector_backend: str = "chroma"
    chroma_dir: str = ".data/chroma"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "code_cartographer"

    data_dir: str = ".data"
    repos_dir: str = ".data/repos"

    max_file_bytes: int = 1_000_000

    agent_max_hops: int = 3

    log_level: str = "INFO"
    log_json: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton accessor. lru_cache makes it cheap to call everywhere."""
    return Settings()
