"""
Shared pytest fixtures for the ShieldBase test suite.

Design principles:
  - Every fixture that touches ChromaDB uses a function-scoped, unique temp directory.
    ChromaDB 1.x (Rust backend) holds an exclusive SQLite lock; sharing dirs across
    tests causes "readonly database" errors.
  - All LLM/embedding calls are patched globally — never hit the real OpenRouter API.
  - Settings lru_cache and all module-level singletons are reset before/after each test.

Key fixtures:
  - fake_embeddings     : Deterministic hash-vector embeddings, no API call
  - rag_env             : All-in-one fixture for ingest/retriever tests — fresh temp
                          store, all env vars set, embeddings patched, caches cleared
  - mock_llm            : MagicMock that mimics ChatOpenAI.invoke()
  - patch_llm           : Patches get_llm() globally for a single test
"""

import gc
import os
import sys
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.embeddings import Embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Fake deterministic embeddings ─────────────────────────────────────────────

class FakeEmbeddings(Embeddings):
    """
    Hash-seeded embeddings — no API call, same input always gives same vector.
    Dimension is small (128) to keep tests fast.
    """

    DIM = 128

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._hash_embed(text)

    def _hash_embed(self, text: str) -> list[float]:
        import random
        rng = random.Random(hash(text) % (2**32))
        return [rng.uniform(-1.0, 1.0) for _ in range(self.DIM)]


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


# ── Singleton reset helpers ────────────────────────────────────────────────────

def _clear_all_singletons() -> None:
    """Reset every module-level singleton and lru_cache the test suite touches."""
    from backend.config import get_settings
    get_settings.cache_clear()

    from backend.rag import retriever as retriever_mod
    retriever_mod.reset_retriever()

    from backend.llm import client as client_mod
    client_mod.reset_clients()

    gc.collect()  # Encourage GC to close any lingering ChromaDB connections


# ── All-in-one fixture for RAG / ingest tests ─────────────────────────────────

@pytest.fixture
def rag_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_embeddings: FakeEmbeddings,
) -> Generator[Path, None, None]:
    """
    Sets up a clean, isolated test environment for ingest and retrieval tests.

    Provides:
      - A unique temporary vectorstore directory (function-scoped — no cross-test sharing)
      - All required env vars set (including API key stub)
      - get_embeddings() patched to return FakeEmbeddings
      - All Settings / retriever / LLM client singletons reset before and after

    Yields:
      Path — the temporary vectorstore directory for this test.

    Usage:
        def test_something(rag_env: Path) -> None:
            from backend.rag.ingest import ingest
            count = ingest(reset=True)
            ...
    """
    store_path = tmp_path / "vectorstore"
    store_path.mkdir()

    # Patch all required env vars for this test only.
    env_overrides = {
        "OPENROUTER_API_KEY": "sk-or-v1-test-key-not-real",
        "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
        "LLM_MODEL": "anthropic/claude-3.5-haiku",
        "EMBEDDING_MODEL": "openai/text-embedding-3-small",
        "VECTOR_STORE_PATH": str(store_path),
        "APP_HOST": "0.0.0.0",
        "APP_PORT": "8000",
        "DEBUG": "true",
    }
    for key, value in env_overrides.items():
        monkeypatch.setenv(key, value)

    # Reset singletons so they pick up the new env vars.
    _clear_all_singletons()

    # Patch all embedding call sites so no real API request is made.
    with (
        patch("backend.llm.client.get_embeddings", return_value=fake_embeddings),
        patch("backend.rag.ingest.get_embeddings", return_value=fake_embeddings),
        patch("backend.rag.retriever.get_embeddings", return_value=fake_embeddings),
    ):
        yield store_path

    # Teardown: release ChromaDB connections and caches.
    _clear_all_singletons()


# ── Mock LLM ───────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_llm() -> MagicMock:
    """MagicMock that mimics ChatOpenAI — returns a static string response."""
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="Mock LLM response.")
    llm.stream.return_value = iter([MagicMock(content="Mock ")])
    return llm


@pytest.fixture
def patch_llm(mock_llm: MagicMock) -> Generator[MagicMock, None, None]:
    """Patch every get_llm() call site to return the mock LLM."""
    with patch("backend.llm.client.get_llm", return_value=mock_llm):
        yield mock_llm


# ── Convenience: full environment (no vectorstore) ────────────────────────────

@pytest.fixture
def override_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Set env vars for tests that need Settings to load but don't need a vectorstore.
    Does NOT set VECTOR_STORE_PATH — use rag_env for tests that touch ChromaDB.
    """
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-key-not-real")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("LLM_MODEL", "anthropic/claude-3.5-haiku")
    monkeypatch.setenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
    monkeypatch.setenv("APP_HOST", "0.0.0.0")
    monkeypatch.setenv("APP_PORT", "8000")

    from backend.config import get_settings
    get_settings.cache_clear()

    yield

    get_settings.cache_clear()
