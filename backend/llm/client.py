"""
OpenRouter-backed LLM and embeddings clients.

Both clients are lazy singletons — constructed once on first access and reused.
All LLM/embedding calls in the codebase must go through these getters so that
tests can patch them in one place.
"""

import logging

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from backend.config import get_settings

logger = logging.getLogger(__name__)

# OpenRouter recommends including these headers for request attribution.
_OPENROUTER_HEADERS: dict[str, str] = {
    "HTTP-Referer": "https://shieldbase.insurance",
    "X-Title": "ShieldBase Insurance Assistant",
}

_CHAT_TIMEOUT_SECONDS = 20.0
_RAG_CHAT_TIMEOUT_SECONDS = 6.0
_EMBEDDING_TIMEOUT_SECONDS = 12.0
_MAX_RETRIES = 1

# Module-level singletons
_llm: ChatOpenAI | None = None
_llm_streaming: ChatOpenAI | None = None
_rag_llm: ChatOpenAI | None = None
_embeddings: OpenAIEmbeddings | None = None


def get_llm(streaming: bool = False) -> ChatOpenAI:
    """Return a ChatOpenAI instance backed by OpenRouter.

    Args:
        streaming: If True, returns the streaming-enabled instance.

    Returns:
        A cached ChatOpenAI configured for the model in settings.
    """
    global _llm, _llm_streaming

    if streaming:
        if _llm_streaming is None:
            settings = get_settings()
            logger.debug("Initialising streaming LLM client (model=%s)", settings.llm_model)
            _llm_streaming = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.openrouter_api_key,
                base_url=settings.openrouter_base_url,
                streaming=True,
                timeout=_CHAT_TIMEOUT_SECONDS,
                max_retries=_MAX_RETRIES,
                default_headers=_OPENROUTER_HEADERS,
            )
        return _llm_streaming

    if _llm is None:
        settings = get_settings()
        logger.debug("Initialising LLM client (model=%s)", settings.llm_model)
        _llm = ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            streaming=False,
            timeout=_CHAT_TIMEOUT_SECONDS,
            max_retries=_MAX_RETRIES,
            default_headers=_OPENROUTER_HEADERS,
        )
    return _llm


def get_embeddings() -> OpenAIEmbeddings:
    """Return an OpenAIEmbeddings instance backed by OpenRouter.

    Returns:
        A cached OpenAIEmbeddings configured for the embedding model in settings.
    """
    global _embeddings

    if _embeddings is None:
        settings = get_settings()
        logger.debug("Initialising embeddings client (model=%s)", settings.embedding_model)
        _embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            timeout=_EMBEDDING_TIMEOUT_SECONDS,
            max_retries=_MAX_RETRIES,
            chunk_size=32,
            default_headers=_OPENROUTER_HEADERS,
        )
    return _embeddings


def get_rag_llm() -> ChatOpenAI:
    """Return a fast, short-timeout chat model for grounded KB answers."""
    global _rag_llm

    if _rag_llm is None:
        settings = get_settings()
        logger.debug("Initialising RAG LLM client (model=%s)", settings.rag_llm_model)
        _rag_llm = ChatOpenAI(
            model=settings.rag_llm_model,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
            streaming=False,
            timeout=_RAG_CHAT_TIMEOUT_SECONDS,
            max_retries=_MAX_RETRIES,
            default_headers=_OPENROUTER_HEADERS,
        )
    return _rag_llm


def reset_clients() -> None:
    """Reset all cached clients. Used in tests to swap in mock implementations."""
    global _llm, _llm_streaming, _rag_llm, _embeddings
    _llm = None
    _llm_streaming = None
    _rag_llm = None
    _embeddings = None
