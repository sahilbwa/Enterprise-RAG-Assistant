"""
Embedding System Module
=======================
Initializes and manages the dense vector embedding model using HuggingFace / sentence-transformers.

How Vector Embeddings Work in RAG:
----------------------------------
    Raw Text (Chunk or Query)
              ↓
    Embedding Model (e.g., all-MiniLM-L6-v2)
              ↓
    Dense Numerical Vector (e.g., 384-dimensional array of floats)

Embeddings represent semantic meaning numerically. Words and concepts with
similar meanings (such as "annual leave" and "vacation entitlement") are positioned
close to each other in high-dimensional vector space.

CRITICAL INVARIANT:
The exact same embedding model and normalization must be used for BOTH indexing
document chunks and encoding user queries. If different models are used, their vector
spaces will not align, causing similarity search to fail completely.
"""

import logging
from typing import Optional, List, Any

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    HuggingFaceEmbeddings = None  # type: ignore

from config import settings

logger = logging.getLogger(__name__)

# Singleton cache for the embedding model instance to avoid expensive reloads
_embeddings_instance: Optional[Any] = None


def get_embeddings():
    """
    Returns the singleton HuggingFaceEmbeddings instance based on settings.EMBEDDING_MODEL.

    Uses sentence-transformers models (default: all-MiniLM-L6-v2), which produce
    384-dimensional embeddings optimized for semantic similarity and fast CPU inference.

    Returns:
        HuggingFaceEmbeddings: The initialized embedding model instance.

    Raises:
        RuntimeError: If the embedding model fails to initialize or dependency is missing.
    """
    global _embeddings_instance
    if _embeddings_instance is None:
        if HuggingFaceEmbeddings is None:
            raise RuntimeError(
                "langchain-huggingface or sentence-transformers is not installed. "
                "Please run: pip install langchain-huggingface sentence-transformers"
            )

        try:
            logger.info(f"Loading embedding model: '{settings.EMBEDDING_MODEL}'...")
            _embeddings_instance = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info(f"Embedding model '{settings.EMBEDDING_MODEL}' loaded successfully.")
        except Exception as e:
            logger.error(
                f"Failed to initialize embedding model '{settings.EMBEDDING_MODEL}': {e}",
                exc_info=True,
            )
            raise RuntimeError(
                f"Could not load embedding model '{settings.EMBEDDING_MODEL}'. "
                f"Please ensure sentence-transformers and torch are installed. Details: {e}"
            )

    return _embeddings_instance


def embed_text(text: str) -> List[float]:
    """
    Helper function to generate an embedding vector for a single string (e.g., query).

    Args:
        text (str): Input text string.

    Returns:
        List[float]: Embedding vector (e.g., 384 dimensions).
    """
    embeddings = get_embeddings()
    return embeddings.embed_query(text)


def embed_documents(texts: List[str]) -> List[List[float]]:
    """
    Helper function to generate embedding vectors for a list of strings (document chunks).

    Args:
        texts (List[str]): List of chunk texts.

    Returns:
        List[List[float]]: List of embedding vectors.
    """
    embeddings = get_embeddings()
    return embeddings.embed_documents(texts)
