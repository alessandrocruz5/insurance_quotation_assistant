"""
Application configuration — loaded from .env at startup.
Fails fast with a clear error if any required variable is missing or invalid.
"""

import logging
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── OpenRouter ─────────────────────────────────────────────────────────────
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # ── Models ─────────────────────────────────────────────────────────────────
    llm_model: str = "anthropic/claude-3.5-haiku"
    rag_llm_model: str = "openai/gpt-4.1-mini"
    embedding_model: str = "openai/text-embedding-3-small"

    # ── Storage ────────────────────────────────────────────────────────────────
    vector_store_path: str = "./data/vectorstore"

    # ── Server ─────────────────────────────────────────────────────────────────
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = False

    @field_validator("openrouter_api_key")
    @classmethod
    def api_key_must_not_be_placeholder(cls, v: str) -> str:
        placeholder = "sk-or-v1-your-key-here"
        if not v.strip() or v.strip() == placeholder:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. "
                "Copy .env.example to .env and add your OpenRouter API key."
            )
        return v.strip()

    @field_validator("app_port")
    @classmethod
    def port_must_be_valid(cls, v: int) -> int:
        if not (1024 <= v <= 65535):
            raise ValueError(f"APP_PORT must be between 1024 and 65535, got {v}")
        return v


@lru_cache
def get_settings() -> Settings:
    """Return the cached Settings singleton. Raises on first call if env is misconfigured."""
    settings = Settings()
    logger.info(
        "Settings loaded — llm=%s embeddings=%s store=%s",
        settings.llm_model,
        settings.embedding_model,
        settings.vector_store_path,
    )
    return settings
