"""
Knowledge base ingestion script.

Loads all markdown documents from data/knowledge_base/, splits them into chunks,
embeds them, and persists to ChromaDB.

Usage:
    python -m backend.rag.ingest              # incremental (skip if store exists)
    python -m backend.rag.ingest --reset      # wipe store and re-ingest
    python -m backend.rag.ingest --check      # print chunk count without ingesting
"""

import argparse
import logging
import shutil
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings
from backend.llm.client import get_embeddings

logger = logging.getLogger(__name__)

KB_DIR = Path("data/knowledge_base")
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
COLLECTION_NAME = "shieldbase_kb"


def _close_vectorstore(vectorstore: Chroma) -> None:
    """Release the underlying Chroma client connection."""
    vectorstore._client.close()


def _load_documents() -> list[Document]:
    """Load all .md files from the knowledge base directory."""
    if not KB_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {KB_DIR.resolve()}\n"
            "Make sure you are running from the project root."
        )

    loader = DirectoryLoader(
        str(KB_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    docs = sorted(loader.load(), key=lambda doc: str(doc.metadata.get("source", "")))
    docs = [doc for doc in docs if doc.page_content.strip()]
    if not docs:
        raise RuntimeError(f"No non-empty .md files found in {KB_DIR.resolve()}")

    logger.info("Loaded %d document(s) from %s", len(docs), KB_DIR)
    return docs


def _add_chunk_metadata(chunks: list[Document]) -> list[Document]:
    """Attach deterministic chunk metadata for traceability and testing."""
    annotated_chunks: list[Document] = []
    for index, chunk in enumerate(chunks):
        source = str(chunk.metadata.get("source", "unknown"))
        metadata = {
            **chunk.metadata,
            "chunk_index": index,
            "chunk_id": f"{Path(source).name}:{index}",
        }
        annotated_chunks.append(Document(page_content=chunk.page_content, metadata=metadata))
    return annotated_chunks


def _split_documents(docs: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks suitable for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Split on section headers first, then paragraphs, then lines, then words.
        separators=["\n## ", "\n### ", "\n\n", "\n", " ", ""],
        length_function=len,
    )
    chunks = _add_chunk_metadata(splitter.split_documents(docs))
    if not chunks:
        raise RuntimeError("Document splitting produced no chunks.")
    logger.info(
        "Split %d document(s) into %d chunks (size=%d, overlap=%d)",
        len(docs),
        len(chunks),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )
    return chunks


def _build_vectorstore(chunks: list[Document], store_path: Path) -> Chroma:
    """Embed chunks and persist to ChromaDB."""
    store_path.mkdir(parents=True, exist_ok=True)
    embeddings = get_embeddings()
    try:
        return Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(store_path),
            collection_name=COLLECTION_NAME,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to build vector store at {store_path.resolve()}."
        ) from exc


def _open_existing_store(store_path: Path) -> Chroma:
    """Open an existing Chroma store with consistent configuration."""
    try:
        return Chroma(
            persist_directory=str(store_path),
            embedding_function=get_embeddings(),
            collection_name=COLLECTION_NAME,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to open vector store at {store_path.resolve()}."
        ) from exc


def ingest(reset: bool = False) -> int:
    """Run the full ingestion pipeline.

    Args:
        reset: If True, delete the existing vector store before ingesting.

    Returns:
        Total number of chunks stored in the vector store.

    Raises:
        FileNotFoundError: If the knowledge base directory does not exist.
        RuntimeError: If no documents are found in the knowledge base.
    """
    settings = get_settings()
    store_path = Path(settings.vector_store_path)

    if reset and store_path.exists():
        shutil.rmtree(store_path)
        logger.info("Cleared existing vector store at %s", store_path)

    if store_path.exists() and any(store_path.iterdir()):
        logger.info(
            "Vector store already exists at %s — skipping ingestion. "
            "Pass --reset to force re-ingestion.",
            store_path,
        )
        vs = _open_existing_store(store_path)
        count = vs._collection.count()
        _close_vectorstore(vs)
        logger.info("Existing store contains %d chunks.", count)
        return count

    docs = _load_documents()
    chunks = _split_documents(docs)
    vs = _build_vectorstore(chunks, store_path)
    count = vs._collection.count()
    _close_vectorstore(vs)
    logger.info("Ingestion complete: %d chunks stored at %s", count, store_path)
    return count


def check_store() -> int:
    """Return the number of chunks currently in the vector store without modifying it."""
    settings = get_settings()
    store_path = Path(settings.vector_store_path)
    if not store_path.exists():
        logger.info("No vector store found at %s", store_path)
        return 0
    if not any(store_path.iterdir()):
        logger.info("Vector store directory exists but is empty: %s", store_path)
        return 0
    vs = _open_existing_store(store_path)
    count = vs._collection.count()
    _close_vectorstore(vs)
    logger.info("Vector store at %s contains %d chunks.", store_path, count)
    return count


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Ingest ShieldBase knowledge base into ChromaDB."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing vector store and re-ingest from scratch.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print the current chunk count without modifying the store.",
    )
    args = parser.parse_args()

    if args.check:
        n = check_store()
        logger.info("Vector store chunk count: %d", n)
    else:
        n = ingest(reset=args.reset)
        logger.info("Done. %d chunks in vector store.", n)
