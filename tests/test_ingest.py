"""
Phase 1 tests — RAG ingestion and retrieval.

All tests that touch ChromaDB use the `rag_env` fixture, which provides:
  - A fresh, function-scoped temp directory per test (no cross-test DB locking)
  - All env vars set (including a stub API key)
  - get_embeddings() patched to FakeEmbeddings (no real API calls)
  - Settings cache and all singletons reset before/after

Coverage:
  - Knowledge base documents exist and are loadable
  - Ingest populates the vector store with a non-zero chunk count
  - Re-running ingest without --reset is idempotent
  - Ingest with --reset clears and re-populates the store
  - Stored chunks include deterministic traceability metadata
  - retrieve() returns the expected number of results
  - retrieve() returns non-empty string content
  - retrieve() rejects empty queries and invalid k values
  - check_store() reports correct count without modifying the store
  - Missing or empty KB/store paths raise clear exceptions
  - Unreadable stores surface explicit RuntimeError failures
"""

from pathlib import Path

import pytest

KB_DIR = Path("data/knowledge_base")
EXPECTED_KB_FILES = [
    "01_company_overview.md",
    "02_auto_insurance.md",
    "03_home_insurance.md",
    "04_life_insurance.md",
    "05_pricing_tiers.md",
    "06_claims_process.md",
    "07_faqs.md",
]


# ── Knowledge base sanity checks (no network, no DB) ──────────────────────────

class TestKnowledgeBaseFiles:
    def test_kb_directory_exists(self) -> None:
        assert KB_DIR.exists(), f"KB directory not found: {KB_DIR.resolve()}"

    def test_all_expected_files_present(self) -> None:
        existing = {f.name for f in KB_DIR.glob("*.md")}
        for expected in EXPECTED_KB_FILES:
            assert expected in existing, f"Missing KB file: {expected}"

    def test_all_files_non_empty(self) -> None:
        for fname in EXPECTED_KB_FILES:
            content = (KB_DIR / fname).read_text(encoding="utf-8")
            assert len(content.strip()) > 100, f"{fname} appears nearly empty"

    def test_all_files_have_heading(self) -> None:
        """Each document must start with a top-level Markdown heading."""
        for fname in EXPECTED_KB_FILES:
            first_line = (KB_DIR / fname).read_text(encoding="utf-8").strip().splitlines()[0]
            assert first_line.startswith("#"), (
                f"{fname} does not start with a Markdown heading: {first_line!r}"
            )

    def test_all_files_cover_expected_topics(self) -> None:
        """Smoke-test that key terms appear in the right documents."""
        checks = {
            "02_auto_insurance.md": ["auto", "vehicle", "collision"],
            "03_home_insurance.md": ["home", "dwelling", "property"],
            "04_life_insurance.md": ["life", "term", "beneficiar"],
            "05_pricing_tiers.md": ["basic", "standard", "comprehensive"],
            "06_claims_process.md": ["claim", "deductible"],
            "07_faqs.md": ["faq", "cancel", "discount"],
        }
        for fname, terms in checks.items():
            content = (KB_DIR / fname).read_text(encoding="utf-8").lower()
            for term in terms:
                assert term in content, (
                    f"Expected term {term!r} not found in {fname}"
                )


# ── Ingestion tests ────────────────────────────────────────────────────────────

class TestIngest:
    def test_ingest_populates_store(self, rag_env: Path) -> None:
        """Ingest must store at least as many chunks as there are KB files."""
        from backend.rag.ingest import ingest

        count = ingest(reset=True)

        assert count >= len(EXPECTED_KB_FILES), (
            f"Expected >= {len(EXPECTED_KB_FILES)} chunks, got {count}"
        )

    def test_ingest_chunk_count_is_sane(self, rag_env: Path) -> None:
        """Sanity check: chunk count should be between 20 and 1000."""
        from backend.rag.ingest import ingest

        count = ingest(reset=True)

        assert 20 <= count <= 1000, (
            f"Chunk count {count} is outside the expected 20–1000 range"
        )

    def test_ingest_is_idempotent(self, rag_env: Path) -> None:
        """Running ingest a second time without --reset must not change the count."""
        from backend.rag.ingest import ingest

        count_first = ingest(reset=True)
        count_second = ingest(reset=False)

        assert count_first == count_second, (
            f"Idempotency violated: first={count_first}, second={count_second}"
        )

    def test_ingest_reset_repopulates(self, rag_env: Path) -> None:
        """ingest(reset=True) twice must produce the same chunk count."""
        from backend.rag.ingest import ingest

        count_first = ingest(reset=True)
        count_reset = ingest(reset=True)

        assert count_reset == count_first, (
            f"Reset changed count unexpectedly: before={count_first}, after={count_reset}"
        )

    def test_ingest_missing_kb_dir_raises(self, rag_env: Path, tmp_path: Path) -> None:
        """ingest() must raise FileNotFoundError when the KB directory is absent."""
        import backend.rag.ingest as ingest_module
        from backend.rag.ingest import ingest

        original_kb_dir = ingest_module.KB_DIR
        try:
            ingest_module.KB_DIR = tmp_path / "no_such_kb"  # type: ignore[assignment]
            with pytest.raises(FileNotFoundError, match="Knowledge base directory not found"):
                ingest(reset=True)
        finally:
            ingest_module.KB_DIR = original_kb_dir

    def test_ingest_empty_kb_dir_raises(self, rag_env: Path, tmp_path: Path) -> None:
        """ingest() must reject a knowledge base directory with no markdown files."""
        import backend.rag.ingest as ingest_module
        from backend.rag.ingest import ingest

        empty_kb_dir = tmp_path / "empty_kb"
        empty_kb_dir.mkdir()

        original_kb_dir = ingest_module.KB_DIR
        try:
            ingest_module.KB_DIR = empty_kb_dir  # type: ignore[assignment]
            with pytest.raises(RuntimeError, match="No non-empty .md files found"):
                ingest(reset=True)
        finally:
            ingest_module.KB_DIR = original_kb_dir

    def test_ingest_chunks_include_traceable_metadata(
        self, rag_env: Path, fake_embeddings: object
    ) -> None:
        """Stored chunks should include deterministic metadata for future source tracing."""
        from backend.rag.ingest import COLLECTION_NAME, ingest
        from backend.rag.retriever import reset_retriever
        from langchain_chroma import Chroma

        count = ingest(reset=True)
        reset_retriever()

        vectorstore = Chroma(
            persist_directory=str(rag_env),
            embedding_function=fake_embeddings,
            collection_name=COLLECTION_NAME,
        )
        records = vectorstore.get(include=["metadatas"], limit=3)
        vectorstore._client.close()

        assert count > 0
        assert records["metadatas"]
        for metadata in records["metadatas"]:
            assert "chunk_index" in metadata
            assert "chunk_id" in metadata
            assert "source" in metadata

    def test_ingest_raises_when_store_cannot_be_opened(
        self, rag_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A corrupt or unreadable existing store should raise a clear RuntimeError."""
        import backend.rag.ingest as ingest_module
        from backend.rag.ingest import ingest

        ingest(reset=True)

        def broken_open_existing_store(store_path: Path) -> object:
            raise RuntimeError(f"Failed to open vector store at {store_path.resolve()}.")

        monkeypatch.setattr(ingest_module, "_open_existing_store", broken_open_existing_store)

        with pytest.raises(RuntimeError, match="Failed to open vector store"):
            ingest(reset=False)


# ── check_store tests ─────────────────────────────────────────────────────────

class TestCheckStore:
    def test_check_store_returns_zero_when_never_ingested(self, rag_env: Path) -> None:
        """check_store() must return 0 when the store directory exists but is empty."""
        from backend.rag.ingest import check_store

        count = check_store()

        assert count == 0

    def test_check_store_matches_ingest_count(self, rag_env: Path) -> None:
        """check_store() must report the same count as ingest() produced."""
        from backend.rag.ingest import ingest, check_store

        ingest_count = ingest(reset=True)
        check_count = check_store()

        assert check_count == ingest_count, (
            f"check_store={check_count} does not match ingest_count={ingest_count}"
        )

    def test_check_store_does_not_modify_store(self, rag_env: Path) -> None:
        """Calling check_store() twice in a row must return the same count."""
        from backend.rag.ingest import ingest, check_store

        ingest(reset=True)
        count_a = check_store()
        count_b = check_store()

        assert count_a == count_b

    def test_check_store_returns_zero_for_empty_directory(self, rag_env: Path) -> None:
        """An empty vectorstore directory should not crash or be treated as populated."""
        from backend.rag.ingest import check_store

        assert check_store() == 0

    def test_check_store_raises_for_unreadable_store(
        self, rag_env: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """check_store() should surface a clear error when the persisted store is unreadable."""
        import backend.rag.ingest as ingest_module
        from backend.rag.ingest import check_store, ingest

        ingest(reset=True)

        def broken_open_existing_store(store_path: Path) -> object:
            raise RuntimeError(f"Failed to open vector store at {store_path.resolve()}.")

        monkeypatch.setattr(ingest_module, "_open_existing_store", broken_open_existing_store)

        with pytest.raises(RuntimeError, match="Failed to open vector store"):
            check_store()


# ── Retrieval tests ───────────────────────────────────────────────────────────

class TestRetriever:
    def _ingest_and_reset_retriever(self) -> None:
        from backend.rag.ingest import ingest
        from backend.rag.retriever import reset_retriever

        ingest(reset=True)
        reset_retriever()  # Force retriever to re-open the freshly ingested store

    def test_retrieve_returns_k_results(self, rag_env: Path) -> None:
        from backend.rag.retriever import retrieve

        self._ingest_and_reset_retriever()
        results = retrieve("auto insurance coverage", k=3)

        assert len(results) == 3

    def test_retrieve_returns_non_empty_strings(self, rag_env: Path) -> None:
        from backend.rag.retriever import retrieve

        self._ingest_and_reset_retriever()
        results = retrieve("ShieldBase life insurance term length", k=5)

        assert len(results) > 0
        for chunk in results:
            assert isinstance(chunk, str) and chunk.strip(), (
                f"Empty or non-string chunk returned: {chunk!r}"
            )

    def test_retrieve_default_k_is_five(self, rag_env: Path) -> None:
        from backend.rag.retriever import retrieve

        self._ingest_and_reset_retriever()
        results = retrieve("home insurance coverage")

        assert len(results) == 5  # Default k=5

    def test_retrieve_raises_when_store_missing(
        self, rag_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """retrieve() must raise RuntimeError if the store was never ingested."""
        from backend.config import get_settings
        from backend.rag.retriever import retrieve, reset_retriever

        empty_dir = tmp_path / "empty_store"
        # Do NOT create it — simulates a never-ingested state

        monkeypatch.setenv("VECTOR_STORE_PATH", str(empty_dir))
        get_settings.cache_clear()
        reset_retriever()

        try:
            with pytest.raises(RuntimeError, match="Vector store not found"):
                retrieve("anything")
        finally:
            get_settings.cache_clear()
            reset_retriever()

    def test_retrieve_raises_for_empty_query(self, rag_env: Path) -> None:
        from backend.rag.retriever import retrieve

        self._ingest_and_reset_retriever()

        with pytest.raises(ValueError, match="query must not be empty"):
            retrieve("   ")

    def test_retrieve_raises_for_non_positive_k(self, rag_env: Path) -> None:
        from backend.rag.retriever import retrieve

        self._ingest_and_reset_retriever()

        with pytest.raises(ValueError, match="k must be greater than 0"):
            retrieve("auto insurance", k=0)

    def test_retrieve_raises_when_store_directory_is_empty(self, rag_env: Path) -> None:
        from backend.config import get_settings
        from backend.rag.retriever import retrieve, reset_retriever

        reset_retriever()

        with pytest.raises(RuntimeError, match="is empty"):
            retrieve("coverage details")

        get_settings.cache_clear()
        reset_retriever()

    def test_retrieve_filters_blank_chunks(self, rag_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from langchain_core.documents import Document

        import backend.rag.retriever as retriever_module
        from backend.rag.retriever import retrieve

        class FakeRetriever:
            def invoke(self, query: str) -> list[Document]:
                assert query == "coverage details"
                return [
                    Document(page_content=" useful answer "),
                    Document(page_content=""),
                    Document(page_content="   "),
                ]

        monkeypatch.setattr(retriever_module, "get_retriever", lambda k=5: FakeRetriever())

        assert retrieve(" coverage details ") == ["useful answer"]
