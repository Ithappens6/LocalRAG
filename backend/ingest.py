"""
ingest.py – Document ingestion pipeline using LlamaIndex + Qdrant + Ollama embeddings.
"""

import os
import logging
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv()

from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    Document,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434")
QDRANT_URL      = os.getenv("QDRANT_URL", "http://qdrant:6333")
EMBED_MODEL     = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL       = os.getenv("LLM_MODEL", "llama3.2")
CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP", "50"))

# Embedding dimension for nomic-embed-text is 768
EMBED_DIM = 768


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def configure_llama_settings():
    """Set global LlamaIndex defaults for embed model and LLM."""
    Settings.embed_model = OllamaEmbedding(
        model_name=EMBED_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
    Settings.llm = Ollama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        request_timeout=300.0,
    )
    Settings.node_parser = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )


def ensure_collection(client: QdrantClient, collection_name: str):
    """Create the Qdrant collection if it does not already exist."""
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        logger.info(f"Created Qdrant collection: {collection_name}")
    else:
        logger.info(f"Using existing Qdrant collection: {collection_name}")


def ingest_file(file_path: str, collection_name: str) -> dict:
    """
    Ingest a single file into Qdrant via LlamaIndex.

    Returns a dict with:
        - chunks: number of nodes ingested
        - collection: collection name
        - filename: original filename
    """
    configure_llama_settings()

    client = get_qdrant_client()
    ensure_collection(client, collection_name)

    path = Path(file_path)
    suffix = path.suffix.lower()

    # ── Parse document ────────────────────────────────────────────────────────
    if suffix == ".pdf":
        from llama_index.readers.file import PDFReader
        reader = PDFReader()
        docs = reader.load_data(file=path)
    elif suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace")
        docs = [Document(text=text, metadata={"filename": path.name})]
    elif suffix == ".docx":
        from llama_index.readers.file import DocxReader
        reader = DocxReader()
        docs = reader.load_data(file=path)
    else:
        # Fallback: read as plain text
        text = path.read_bytes().decode("utf-8", errors="replace")
        docs = [Document(text=text, metadata={"filename": path.name})]

    # Attach filename metadata to all documents
    for doc in docs:
        doc.metadata["filename"] = path.name
        doc.metadata["source"]   = str(path)

    # ── Build index / upsert vectors ─────────────────────────────────────────
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
    )
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    index = VectorStoreIndex.from_documents(
        docs,
        storage_context=storage_context,
        show_progress=False,
    )

    # Approximate chunk count (nodes produced by the splitter)
    node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = node_parser.get_nodes_from_documents(docs)

    logger.info(f"Ingested {len(nodes)} chunks from '{path.name}' into '{collection_name}'")
    return {
        "filename": path.name,
        "collection": collection_name,
        "chunks": len(nodes),
    }


def get_query_engine(collection_name: str):
    """Return a LlamaIndex query engine backed by the given Qdrant collection."""
    configure_llama_settings()

    client = get_qdrant_client()
    ensure_collection(client, collection_name)
    
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
    )
    index = VectorStoreIndex.from_vector_store(vector_store)
    return index.as_query_engine(
        similarity_top_k=4,
        streaming=True,
    )
