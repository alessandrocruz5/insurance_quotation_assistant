"""
Retrieval wrapper around the persisted ChromaDB vector store.

Exposes two public interfaces:
  - get_retriever(k)  — returns a LangChain VectorStoreRetriever (for use in chains)
  - retrieve(query, k) — returns a plain list of text chunks (for use in nodes)

The underlying Chroma instance is a lazy singleton — created on first access and
reused for the lifetime of the process. Tests can swap it out via reset_retriever().
"""

import logging
from pathlib import Path
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings
from backend.llm.client import get_embeddings
from backend.rag.ingest import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTION_NAME, KB_DIR

logger = logging.getLogger(__name__)

_vectorstore: Chroma | None = None
_lexical_chunks: list[str] | None = None


def _validate_k(k: int) -> None:
    """Ensure the requested retrieval count is valid."""
    if k <= 0:
        raise ValueError(f"k must be greater than 0, got {k}")


def _validate_query(query: str) -> str:
    """Return a normalized query string or raise on invalid input."""
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("query must not be empty")
    return normalized_query


def _get_vectorstore() -> Chroma:
    """Return (or lazily create) the Chroma singleton."""
    global _vectorstore

    if _vectorstore is None:
        settings = get_settings()
        store_path = Path(settings.vector_store_path)

        if not store_path.exists():
            raise RuntimeError(
                f"Vector store not found at {store_path.resolve()}. "
                "Run `python -m backend.rag.ingest` to populate it first."
            )
        if not any(store_path.iterdir()):
            raise RuntimeError(
                f"Vector store at {store_path.resolve()} is empty. "
                "Run `python -m backend.rag.ingest --reset` to populate it."
            )

        logger.info("Loading vector store from %s", store_path)
        try:
            _vectorstore = Chroma(
                persist_directory=str(store_path),
                embedding_function=get_embeddings(),
                collection_name=COLLECTION_NAME,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load vector store from {store_path.resolve()}."
            ) from exc
        count = _vectorstore._collection.count()
        logger.info("Vector store loaded: %d chunks available.", count)

    return _vectorstore


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _load_lexical_chunks() -> list[str]:
    global _lexical_chunks
    if _lexical_chunks is not None:
        return _lexical_chunks

    docs: list[Document] = []
    for path in sorted(KB_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        if content:
            docs.append(Document(page_content=content, metadata={"source": str(path)}))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
        length_function=len,
    )
    _lexical_chunks = [
        chunk.page_content.strip()
        for chunk in splitter.split_documents(docs)
        if chunk.page_content.strip()
    ]
    logger.info("Loaded %d lexical fallback chunks from knowledge base", len(_lexical_chunks))
    return _lexical_chunks


def retrieve_lexical(query: str, k: int = 5) -> list[str]:
    """Retrieve top-k chunks using local lexical overlap only."""
    normalized_query = _validate_query(query)
    _validate_k(k)
    query_terms = _tokenize(normalized_query)
    if not query_terms:
        return []

    scored: list[tuple[int, str]] = []
    for chunk in _load_lexical_chunks():
        overlap = len(query_terms & _tokenize(chunk))
        if overlap:
            scored.append((overlap, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    results = [chunk for _, chunk in scored[:k]]
    logger.info("Lexical fallback returned %d chunks for query %.80s", len(results), normalized_query)
    return results


def _lexical_retrieve(query: str, k: int) -> list[str]:
    query_terms = _tokenize(query)
    if not query_terms:
        return []

    scored: list[tuple[int, str]] = []
    for chunk in _load_lexical_chunks():
        overlap = len(query_terms & _tokenize(chunk))
        if overlap:
            scored.append((overlap, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    results = [chunk for _, chunk in scored[:k]]
    logger.info("Lexical fallback returned %d chunks for query %.80s", len(results), query)
    return results


def get_retriever(k: int = 5) -> VectorStoreRetriever:
    """Return a LangChain retriever configured to return the top-k results.

    Args:
        k: Number of chunks to retrieve per query.

    Returns:
        A VectorStoreRetriever backed by the persisted ChromaDB store.
    """
    _validate_k(k)
    return _get_vectorstore().as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


def retrieve(query: str, k: int = 5) -> list[str]:
    """Retrieve the top-k most relevant text chunks for a query.

    Args:
        query: The user's question or search string.
        k: Number of chunks to return.

    Returns:
        A list of text strings (document content), most relevant first.
    """
    normalized_query = _validate_query(query)
    _validate_k(k)
    retriever = get_retriever(k=k)
    try:
        docs = retriever.invoke(normalized_query)
        chunks = [doc.page_content.strip() for doc in docs if doc.page_content.strip()]
        logger.debug("Retrieved %d vector chunks for query: %.80s", len(chunks), normalized_query)
        if chunks:
            return chunks
        logger.warning("Vector retrieval returned no chunks; falling back to lexical search")
    except Exception as exc:
        logger.warning("Vector retrieval failed (%s); falling back to lexical search", exc)

    return retrieve_lexical(normalized_query, k)


def reset_retriever() -> None:
    """Close the cached vectorstore and clear the singleton.

    Used in tests to release the ChromaDB connection before the next test opens
    a fresh store at a different path.
    """
    global _vectorstore, _lexical_chunks
    if _vectorstore is not None:
        try:
            _vectorstore._client.close()
        except AttributeError:
            logger.debug("Cached vector store client was already unavailable during reset.")
    _vectorstore = None
    _lexical_chunks = None
