"""
Semantic Retriever Module
=========================
Performs semantic similarity retrieval from the Chroma vector database.

Semantic Search vs. Keyword Search:
-----------------------------------
Traditional keyword search (e.g., BM25, TF-IDF) looks for exact lexical matches.
If a user queries "What is the vacation entitlement?", keyword search fails if the
document uses "annual leave" instead of "vacation".

Semantic similarity search converts the query into a high-dimensional dense vector
and computes cosine similarity against stored chunk vectors in ChromaDB. Because
synonyms and semantically related terms occupy neighboring regions in vector space,
the system accurately identifies relevant passages even when phrasing differs completely.

Hybrid Retrieval Extension Architecture:
----------------------------------------
To combine keyword precision with semantic breadth:
    Query ──┬──► Dense Vector Search (ChromaDB) ───► Rank List 1 ──┬──► Reciprocal Rank ──► Top-K
            └──► Sparse Lexical Search (BM25)  ───► Rank List 2 ──┘     Fusion (RRF)
This module provides the primary vector-based retriever while maintaining a clean
interface ready for hybrid composition.
"""

import logging
from typing import List, Tuple, Optional

try:
    from langchain_core.documents import Document
except ImportError:
    from src.document_loader import Document  # type: ignore

from config import settings
from src.vector_store import load_vector_store, check_db_exists

logger = logging.getLogger(__name__)


def retrieve_documents(
    query: str,
    top_k: Optional[int] = None,
    score_threshold: Optional[float] = None,
) -> List[Tuple[Document, float]]:
    """
    Performs semantic similarity search over the persistent Chroma vector store.

    Retrieval Workflow:
    -------------------
    1. Check if the vector store exists. If not, return an empty list.
    2. Convert query to vector embedding and query ChromaDB for top-K nearest neighbors.
    3. Filter results against the relevance score threshold (hallucination protection).
    4. Return list of (Document, relevance_score) tuples sorted by relevance.

    Args:
        query (str): The natural language query from the user.
        top_k (int, optional): Number of chunks to retrieve. Defaults to settings.TOP_K.
        score_threshold (float, optional): Minimum relevance score in [0.0, 1.0].
            Defaults to settings.RELEVANCE_THRESHOLD.

    Returns:
        List[Tuple[Document, float]]: Retrieved document chunks with similarity scores.
    """
    if not query or not query.strip():
        logger.warning("Empty query passed to retriever.")
        return []

    if not check_db_exists():
        logger.warning("Vector database does not exist. Cannot perform retrieval.")
        return []

    effective_k = top_k if top_k is not None else settings.TOP_K
    effective_threshold = (
        score_threshold if score_threshold is not None else settings.RELEVANCE_THRESHOLD
    )

    try:
        vectorstore = load_vector_store()

        # Chroma's similarity_search_with_relevance_scores returns List[Tuple[Document, float]]
        raw_results: List[Tuple[Document, float]] = (
            vectorstore.similarity_search_with_relevance_scores(
                query=query,
                k=effective_k,
            )
        )

        logger.info(
            f"Query: '{query}' -> Retrieved {len(raw_results)} raw candidate chunks."
        )

        # Enforce the relevance score threshold to filter out irrelevant context
        filtered_results: List[Tuple[Document, float]] = [
            (doc, score)
            for doc, score in raw_results
            if score >= effective_threshold
        ]

        # Sort descending by relevance score
        filtered_results.sort(key=lambda x: x[1], reverse=True)

        logger.info(
            f"Filtered to {len(filtered_results)} chunks meeting relevance threshold >= {effective_threshold}."
        )
        return filtered_results

    except Exception as e:
        logger.error(f"Error during semantic retrieval: {e}", exc_info=True)
        return []


class SemanticRetriever:
    """
    Object-oriented wrapper around the retrieval function, adhering to LangChain
    retriever patterns for seamless integration into custom chains.
    """

    def __init__(
        self,
        top_k: int = settings.TOP_K,
        score_threshold: float = settings.RELEVANCE_THRESHOLD,
    ):
        self.top_k = top_k
        self.score_threshold = score_threshold

    def get_relevant_documents(self, query: str) -> List[Document]:
        """Returns only the Document objects matching the query criteria."""
        results = retrieve_documents(
            query=query,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )
        return [doc for doc, _ in results]

    def get_relevant_documents_with_scores(
        self, query: str
    ) -> List[Tuple[Document, float]]:
        """Returns both Document objects and their relevance scores."""
        return retrieve_documents(
            query=query,
            top_k=self.top_k,
            score_threshold=self.score_threshold,
        )
