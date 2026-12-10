"""
RAG Pipeline Orchestration Module
=================================
Orchestrates the complete Retrieval-Augmented Generation lifecycle:

    User Question
         ↓
    Retriever (Semantic Similarity Search in ChromaDB)
         ↓
    Top-K Relevant Chunks (Filtered by Relevance Threshold)
         ↓
    Context Construction & Hallucination Guard
         ↓
    Enterprise Prompt (Strict Grounding & Source Attribution)
         ↓
    LLM Generation (Ollama / OpenAI)
         ↓
    Structured Output: Answer + Validated Source Citations

Design Principles:
------------------
- Accuracy > Creativity: Answers are strictly grounded in retrieved documents.
- Hallucination Protection: If no documents satisfy the relevance score threshold,
  the system immediately informs the user without blindly forwarding the query to the LLM.
- Source Citation: Every answer is returned with provenance metadata (filename, page, score).
- Conversation Memory: Multi-turn chat history is passed for disambiguation without overriding facts.
"""

import os
import logging
from typing import Dict, Any, List, Optional
from config import settings
from src.retriever import retrieve_documents
from src.llm import get_llm
from src.prompts import RAG_PROMPT, NO_CONTEXT_FALLBACK_MESSAGE

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Main RAG pipeline coordinating retrieval, context preparation, and generation.
    """

    def __init__(self):
        """Initializes the pipeline with the configured LLM."""
        self.llm = None
        self._init_error = None
        try:
            self.llm = get_llm()
            logger.info("RAGPipeline initialized successfully with LLM.")
        except Exception as e:
            self._init_error = str(e)
            logger.error(f"RAGPipeline could not initialize LLM: {e}", exc_info=True)

    def answer_question(
        self,
        question: str,
        chat_history: Optional[str] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Executes the end-to-end RAG workflow for a user query.

        Args:
            question (str): The user's query string.
            chat_history (str, optional): Formatted conversation history.
            top_k (int, optional): Override for number of chunks to retrieve.
            score_threshold (float, optional): Override for minimum similarity threshold.

        Returns:
            Dict[str, Any]:
                {
                    "answer": str,
                    "sources": List[Dict[str, Any]]
                }
                where each source contains:
                    - filename (str): Source document name
                    - page (int or None): Page number if applicable
                    - relevance_score (float): Cosine similarity score

        Raises:
            ValueError: If the input question is empty or contains only whitespace.
        """
        # Step 0: Input validation
        if not question or not question.strip():
            logger.warning("Rejected empty query.")
            raise ValueError("Question cannot be empty. Please provide a valid question.")

        query = question.strip()
        logger.info(f"Processing query: '{query}'")

        # Check if LLM is ready
        if self.llm is None:
            # Try to reinitialize in case configuration or service changed
            try:
                self.llm = get_llm()
                self._init_error = None
            except Exception as e:
                logger.error(f"LLM still unavailable: {e}")
                return {
                    "answer": (
                        "System Configuration Error: The Language Model could not be initialized. "
                        f"Details: {self._init_error or e}. "
                        "Please verify your LLM service (e.g., `ollama serve` and `ollama pull llama3`)."
                    ),
                    "sources": [],
                }

        # Step 1: Semantic Retrieval
        retrieved_results = retrieve_documents(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        # Step 2: Hallucination Protection
        # If no chunks exceed the relevance threshold, do NOT send query to LLM.
        if not retrieved_results:
            logger.info(
                f"No documents met the relevance threshold for query: '{query}'. "
                "Returning anti-hallucination fallback."
            )
            return {
                "answer": NO_CONTEXT_FALLBACK_MESSAGE,
                "sources": [],
            }

        # Step 3: Context Construction and Source Extraction
        context_blocks: List[str] = []
        sources: List[Dict[str, Any]] = []
        seen_sources = set()

        for idx, (doc, score) in enumerate(retrieved_results, 1):
            meta = doc.metadata or {}
            filename = meta.get("filename") or os.path.basename(meta.get("source", "Document"))
            page = meta.get("page")

            # Format source tag in context for citation
            page_str = f", Page {page}" if page not in (None, "N/A") else ""
            context_blocks.append(
                f"--- Excerpt {idx} [Source: {filename}{page_str}] ---\n{doc.page_content.strip()}"
            )

            # Deduplicate source entries for the citation list
            source_key = (filename, page)
            if source_key not in seen_sources:
                seen_sources.add(source_key)
                sources.append({
                    "filename": filename,
                    "page": page if page not in ("N/A",) else None,
                    "relevance_score": round(float(score), 3),
                })

        context_str = "\n\n".join(context_blocks)
        history_str = chat_history.strip() if chat_history and chat_history.strip() else "None"

        # Step 4: Generation via LLM
        logger.info(
            f"Invoking LLM with {len(retrieved_results)} context chunk(s) from {len(sources)} source(s)."
        )
        chain = RAG_PROMPT | self.llm

        try:
            response = chain.invoke({
                "context": context_str,
                "chat_history": history_str,
                "question": query,
            })

            answer_text = response.content if hasattr(response, "content") else str(response)
            logger.info("Successfully generated grounded answer.")

            return {
                "answer": answer_text,
                "sources": sources,
            }

        except Exception as e:
            error_str = str(e)
            logger.error(f"Error during LLM inference: {error_str}", exc_info=True)

            # Provide actionable message to the caller
            if "connection refused" in error_str.lower() or "connecterror" in error_str.lower():
                user_msg = (
                    "Could not connect to the local Ollama server at "
                    f"{settings.OLLAMA_BASE_URL}. Please start Ollama using `ollama serve`."
                )
            elif "not found" in error_str.lower() and settings.LLM_MODEL in error_str:
                user_msg = (
                    f"The specified Ollama model '{settings.LLM_MODEL}' was not found. "
                    f"Please pull it by running: `ollama pull {settings.LLM_MODEL}`."
                )
            else:
                user_msg = f"An error occurred while generating the response: {error_str}"

            return {
                "answer": user_msg,
                "sources": sources,
            }
