"""
Vector Database Module (ChromaDB)
==================================
Manages the persistent Chroma vector store, indexing, duplicate detection via SHA-256,
and document lifecycle operations.

Core Principles:
----------------
- Persistent Storage: Embeddings are written to disk under `vectorstore/` and
  reloaded on application startup without regenerating vectors.
- Duplicate Detection: Document-level and chunk-level SHA-256 hashing prevents
  redundant embedding generation and storage.
- Document Re-indexing: If an existing document is uploaded with modified content
  (changed hash), the old chunks are removed and the new ones indexed.
"""

import os
import shutil
import hashlib
import logging
from typing import List, Dict, Any, Optional

try:
    from langchain_core.documents import Document
except ImportError:
    from src.document_loader import Document  # type: ignore

try:
    from langchain_chroma import Chroma
except ImportError:
    Chroma = None  # type: ignore

from config import settings
from src.embeddings import get_embeddings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "enterprise_knowledge_base"


def _compute_hash(content: str) -> str:
    """Computes SHA-256 hex digest of a string."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def check_db_exists() -> bool:
    """
    Checks whether a valid, non-empty ChromaDB vector database exists on disk.
    Verifies that the directory exists and contains the sqlite database file.
    """
    db_dir = settings.VECTOR_DB_DIR
    if not os.path.exists(db_dir) or not os.path.isdir(db_dir):
        return False

    # ChromaDB persistent directory contains chroma.sqlite3
    sqlite_path = os.path.join(db_dir, "chroma.sqlite3")
    if os.path.exists(sqlite_path):
        return True

    # Check for any data files other than .gitkeep
    files = [f for f in os.listdir(db_dir) if f != ".gitkeep"]
    return len(files) > 0


def load_vector_store():
    """
    Loads and returns the existing persistent Chroma vector store.
    Uses the configured singleton embedding model.

    Returns:
        Chroma: LangChain Chroma vector store connected to persistent storage.
    """
    if Chroma is None:
        raise RuntimeError(
            "langchain-chroma or chromadb is not installed. "
            "Please run: pip install langchain-chroma chromadb"
        )
    embeddings = get_embeddings()
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=settings.VECTOR_DB_DIR,
        embedding_function=embeddings,
    )


def create_vector_store(documents: List[Document]):
    """
    Creates and persists a new vector store from an initial list of document chunks.

    Args:
        documents (List[Document]): Initial document chunks to index.

    Returns:
        Chroma: The newly created vector store instance.
    """
    if Chroma is None:
        raise RuntimeError(
            "langchain-chroma or chromadb is not installed. "
            "Please run: pip install langchain-chroma chromadb"
        )
    embeddings = get_embeddings()
    os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)

    # Ensure each chunk has a chunk_hash
    for doc in documents:
        if "chunk_hash" not in doc.metadata:
            doc.metadata["chunk_hash"] = _compute_hash(doc.page_content)

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=settings.VECTOR_DB_DIR,
    )
    logger.info(f"Created persistent vector store with {len(documents)} chunks.")
    return vectorstore


def check_file_status(filename: str, file_hash: str) -> str:
    """
    Determines if an uploaded file is:
        - 'already_indexed': Exact same filename and SHA-256 hash already exists.
        - 'modified': Same filename exists, but SHA-256 hash differs (content changed).
        - 'new': Filename does not exist in the database.

    Args:
        filename (str): Name of the uploaded file.
        file_hash (str): SHA-256 hash of the uploaded file.

    Returns:
        str: 'already_indexed' | 'modified' | 'new'
    """
    if not check_db_exists():
        return "new"

    try:
        vectorstore = load_vector_store()
        existing = vectorstore.get(include=["metadatas"])
        metadatas = existing.get("metadatas", []) or []

        matching_hashes = set()
        filename_found = False

        for meta in metadatas:
            if not meta:
                continue
            meta_fname = meta.get("filename") or os.path.basename(meta.get("source", ""))
            if meta_fname == filename:
                filename_found = True
                stored_hash = meta.get("file_hash")
                if stored_hash:
                    matching_hashes.add(stored_hash)

        if not filename_found:
            return "new"

        if file_hash in matching_hashes:
            return "already_indexed"
        else:
            return "modified"

    except Exception as e:
        logger.warning(f"Could not inspect existing documents for status check: {e}")
        return "new"


def remove_file(filename: str) -> int:
    """
    Removes all chunks associated with a filename from the vector store.
    Used when re-indexing a modified document.

    Args:
        filename (str): The filename whose chunks should be deleted.

    Returns:
        int: Number of chunk IDs removed.
    """
    if not check_db_exists():
        return 0

    try:
        vectorstore = load_vector_store()
        existing = vectorstore.get(include=["metadatas"])
        ids = existing.get("ids", [])
        metadatas = existing.get("metadatas", [])

        ids_to_delete = []
        for doc_id, meta in zip(ids, metadatas):
            if not meta:
                continue
            meta_fname = meta.get("filename") or os.path.basename(meta.get("source", ""))
            if meta_fname == filename:
                ids_to_delete.append(doc_id)

        if ids_to_delete:
            vectorstore.delete(ids=ids_to_delete)
            logger.info(f"Deleted {len(ids_to_delete)} old chunks for file: {filename}")
            return len(ids_to_delete)

        return 0
    except Exception as e:
        logger.error(f"Failed to remove chunks for {filename}: {e}", exc_info=True)
        return 0


def add_documents(documents: List[Document]) -> Dict[str, Any]:
    """
    Adds document chunks to the persistent vector store with duplicate detection.

    Duplicate Detection Mechanism:
    ------------------------------
    1. Checks if each chunk's content hash already exists in the vector store.
    2. Filters out duplicates so vectors are NOT generated or stored redundantly.
    3. Handles initial creation if the vector store does not exist yet.

    Args:
        documents (List[Document]): The chunked documents to add.

    Returns:
        Dict[str, Any]:
            {
                "added": int,      # Count of newly indexed chunks
                "skipped": int,    # Count of duplicate chunks skipped
                "total": int       # Total chunks evaluated
            }
    """
    if not documents:
        return {"added": 0, "skipped": 0, "total": 0}

    # If the database does not exist yet, create it with deduplicated initial documents
    if not check_db_exists():
        logger.info("Vector database does not exist. Initializing new persistent store.")
        seen_hashes = set()
        unique_docs = []
        skipped = 0

        for doc in documents:
            c_hash = _compute_hash(doc.page_content)
            if c_hash in seen_hashes:
                skipped += 1
            else:
                doc.metadata["chunk_hash"] = c_hash
                seen_hashes.add(c_hash)
                unique_docs.append(doc)

        if unique_docs:
            create_vector_store(unique_docs)

        return {"added": len(unique_docs), "skipped": skipped, "total": len(documents)}

    vectorstore = load_vector_store()

    # Collect existing chunk hashes from the collection metadata
    existing_hashes = set()
    try:
        existing = vectorstore.get(include=["metadatas"])
        if existing and existing.get("metadatas"):
            for meta in existing["metadatas"]:
                if meta and "chunk_hash" in meta:
                    existing_hashes.add(meta["chunk_hash"])
    except Exception as e:
        logger.warning(f"Could not retrieve existing chunk hashes: {e}")

    docs_to_add = []
    skipped = 0

    for doc in documents:
        c_hash = _compute_hash(doc.page_content)
        if c_hash in existing_hashes:
            skipped += 1
        else:
            doc.metadata["chunk_hash"] = c_hash
            docs_to_add.append(doc)
            existing_hashes.add(c_hash)  # Guard against duplicates within this batch

    if docs_to_add:
        vectorstore.add_documents(docs_to_add)
        logger.info(
            f"Successfully added {len(docs_to_add)} new chunks. "
            f"Skipped {skipped} duplicates."
        )
    else:
        logger.info(f"All {len(documents)} chunks were identified as duplicates. None added.")

    return {
        "added": len(docs_to_add),
        "skipped": skipped,
        "total": len(documents),
    }


def get_document_count() -> int:
    """
    Returns the total number of document chunks indexed in the vector store.
    Returns 0 if the database does not exist.
    """
    if not check_db_exists():
        return 0

    try:
        vectorstore = load_vector_store()
        existing = vectorstore.get(include=[])
        return len(existing.get("ids", []))
    except Exception as e:
        logger.error(f"Error fetching document count: {e}")
        return 0


def get_indexed_files() -> List[str]:
    """
    Returns a sorted list of unique source filenames currently indexed in the store.
    """
    if not check_db_exists():
        return []

    try:
        vectorstore = load_vector_store()
        existing = vectorstore.get(include=["metadatas"])
        sources = set()
        if existing and existing.get("metadatas"):
            for meta in existing["metadatas"]:
                if meta:
                    name = meta.get("filename") or os.path.basename(meta.get("source", ""))
                    if name:
                        sources.add(name)
        return sorted(list(sources))
    except Exception as e:
        logger.error(f"Error fetching indexed files: {e}")
        return []


def get_indexed_files_summary() -> List[Dict[str, Any]]:
    """
    Returns detailed summary for each indexed file.
    """
    if not check_db_exists():
        return []

    try:
        vectorstore = load_vector_store()
        existing = vectorstore.get(include=["metadatas"])
        file_summary: Dict[str, Dict[str, Any]] = {}

        if existing and existing.get("metadatas"):
            for meta in existing["metadatas"]:
                if not meta:
                    continue
                name = meta.get("filename") or os.path.basename(meta.get("source", "Unknown"))
                ftype = meta.get("file_type", "unknown")

                if name not in file_summary:
                    file_summary[name] = {
                        "filename": name,
                        "file_type": ftype,
                        "chunks": 0,
                        "status": "Indexed",
                    }
                file_summary[name]["chunks"] += 1

        return list(file_summary.values())
    except Exception as e:
        logger.error(f"Error fetching file summary: {e}")
        return []


def delete_database() -> bool:
    """
    Deletes the persistent Chroma vector store directory from disk.
    Resets the persistent storage to a fresh state.

    Returns:
        bool: True if successfully deleted, False otherwise.
    """
    if os.path.exists(settings.VECTOR_DB_DIR):
        try:
            shutil.rmtree(settings.VECTOR_DB_DIR)
            os.makedirs(settings.VECTOR_DB_DIR, exist_ok=True)
            logger.info(f"Successfully deleted vector store at: {settings.VECTOR_DB_DIR}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete vector database: {e}", exc_info=True)
            return False
    return False
