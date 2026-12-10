"""
Text Chunking Module
====================
Splits documents into coherent semantic chunks using RecursiveCharacterTextSplitter.

Why Chunking is Required in RAG:
---------------------------------
1. Context Windows: Large Language Models (LLMs) have finite context windows.
   Sending entire 100-page enterprise manuals exceeds token limits and degrades attention.

2. Semantic Coherence: A chunk that covers a single coherent topic or policy section
   generates a much more accurate vector embedding than an entire mixed-topic document.

3. Retrieval Granularity: Users ask specific questions (e.g., "What is the laptop return deadline?").
   Chunking allows the retriever to surface the exact relevant paragraph rather than an
   unwieldy entire document.

4. Chunk Overlap: Configurable overlap (e.g., 200 characters) ensures that boundary context
   and sentences spanning chunk borders are not abruptly severed, maintaining continuity.
"""

import logging
from typing import List

try:
    from langchain_core.documents import Document
except ImportError:
    from src.document_loader import Document  # type: ignore

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    RecursiveCharacterTextSplitter = None  # type: ignore

from config import settings

logger = logging.getLogger(__name__)


def _fallback_recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Fallback recursive text splitter when langchain_text_splitters is not yet installed."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += step
    return chunks


def split_documents(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """
    Splits input documents into smaller chunks using RecursiveCharacterTextSplitter
    while preserving all document metadata (source, filename, page, file_hash).

    The recursive splitter tries separators in order: ["\\n\\n", "\\n", ". ", " ", ""]
    to keep paragraphs, sentences, and words intact wherever possible.

    Args:
        documents (List[Document]): List of loaded LangChain Document objects.
        chunk_size (int, optional): Maximum chunk size in characters. Defaults to settings.CHUNK_SIZE.
        chunk_overlap (int, optional): Character overlap between consecutive chunks. Defaults to settings.CHUNK_OVERLAP.

    Returns:
        List[Document]: List of chunked Document objects.
    """
    if not documents:
        logger.info("No documents provided for splitting.")
        return []

    effective_chunk_size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    effective_chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    # Guard against invalid overlap >= chunk_size
    if effective_chunk_overlap >= effective_chunk_size:
        logger.warning(
            f"Chunk overlap ({effective_chunk_overlap}) >= chunk size ({effective_chunk_size}). "
            f"Clamping overlap to {effective_chunk_size // 5}."
        )
        effective_chunk_overlap = effective_chunk_size // 5

    try:
        if RecursiveCharacterTextSplitter is not None:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=effective_chunk_size,
                chunk_overlap=effective_chunk_overlap,
                length_function=len,
                is_separator_regex=False,
                separators=["\n\n", "\n", ". ", " ", ""],
            )
            chunks = text_splitter.split_documents(documents)
        else:
            # Standalone fallback chunker
            chunks = []
            for doc in documents:
                split_texts = _fallback_recursive_split(
                    doc.page_content, effective_chunk_size, effective_chunk_overlap
                )
                for part in split_texts:
                    chunks.append(Document(page_content=part, metadata=dict(doc.metadata)))

        logger.info(
            f"Split {len(documents)} document(s) into {len(chunks)} chunks "
            f"(size={effective_chunk_size}, overlap={effective_chunk_overlap})."
        )
        return chunks

    except Exception as e:
        logger.error(f"Error splitting documents: {e}", exc_info=True)
        raise
