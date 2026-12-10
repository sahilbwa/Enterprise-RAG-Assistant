"""
Document Loader Module
======================
Handles the ingestion of raw enterprise documents (PDF, DOCX, TXT) into LangChain
Document structures with rich, preserved metadata.

What Document Loading Means in RAG:
-----------------------------------
Document loading is the entry point of the RAG ingestion pipeline. External files
in disparate formats (unstructured PDFs, structured Word documents, plain text logs)
must be read, their textual contents extracted, and associated with provenance
metadata (source filename, page number, file type, SHA-256 hash).

Preserving accurate metadata is critical for subsequent retrieval, citation,
and source attribution, allowing the end user to verify exactly which document
and page provided the information for any generated answer.
"""

import os
import hashlib
import logging
from typing import List

# Graceful import of LangChain Document
try:
    from langchain_core.documents import Document
except ImportError:
    class Document:  # type: ignore
        """Lightweight fallback Document container when LangChain is not yet installed."""
        def __init__(self, page_content: str, metadata: dict = None):
            self.page_content = page_content
            self.metadata = metadata or {}

        def __repr__(self):
            return f"Document(page_content='{self.page_content[:30]}...', metadata={self.metadata})"

# Graceful import of specific format loaders
try:
    from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
except ImportError:
    PyPDFLoader = None  # type: ignore
    Docx2txtLoader = None  # type: ignore
    TextLoader = None  # type: ignore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def compute_file_sha256(file_path: str) -> str:
    """
    Computes the SHA-256 cryptographic hash of a file.

    Used for duplicate detection and document change tracking.
    If the file content changes, its hash changes, allowing the system
    to detect updates and trigger re-indexing.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_documents(file_path: str) -> List[Document]:
    """
    Detects the file extension, selects the appropriate LangChain document loader,
    extracts the text content, and enriches every document with provenance metadata.

    Supported formats:
        - PDF (.pdf) via PyPDFLoader (preserves page numbers)
        - DOCX/DOC (.docx, .doc) via Docx2txtLoader
        - TXT (.txt) via TextLoader (UTF-8 encoded)

    Enriched Metadata Schema:
        {
            "source": "Leave_Policy.pdf",       # Clean filename or path for display
            "filename": "Leave_Policy.pdf",     # Base filename without directory
            "page": 4,                          # Page number (1-based for PDF, None for TXT/DOCX)
            "file_type": "pdf",                 # Clean extension (pdf, docx, txt)
            "file_hash": "a1b2c3d4..."          # SHA-256 content hash
        }

    Args:
        file_path (str): Path to the document file.

    Returns:
        List[Document]: List of LangChain Document objects with enriched metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is unsupported.
    """
    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")

    filename = os.path.basename(file_path)
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext not in [".pdf", ".docx", ".doc", ".txt"]:
        logger.error(f"Unsupported file format: '{ext}' for file {filename}")
        raise ValueError(
            f"Unsupported file extension: '{ext}'. Supported formats are: .pdf, .docx, .txt"
        )

    # Calculate SHA-256 hash for duplicate detection
    file_hash = compute_file_sha256(file_path)

    try:
        if ext == ".pdf":
            if PyPDFLoader is None:
                raise ImportError("pypdf is required to load PDF documents. Run `pip install pypdf`.")
            loader = PyPDFLoader(file_path)
            documents = loader.load()

        elif ext in [".docx", ".doc"]:
            if Docx2txtLoader is None:
                raise ImportError("docx2txt is required to load Word documents. Run `pip install docx2txt`.")
            loader = Docx2txtLoader(file_path)
            documents = loader.load()

        elif ext == ".txt":
            if TextLoader is not None:
                loader = TextLoader(file_path, encoding="utf-8")
                documents = loader.load()
            else:
                # Built-in fallback reader for TXT files
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    text_content = f.read()
                documents = [Document(page_content=text_content, metadata={"source": file_path})]

        if not documents:
            logger.warning(f"No text extracted from {filename} (empty file)")
            return []

        # Standardize and enrich metadata across all loaders
        for doc in documents:
            clean_type = ext.lstrip(".")
            doc.metadata["filename"] = filename
            doc.metadata["file_type"] = clean_type
            doc.metadata["file_hash"] = file_hash

            # Standardize source to filename for clean citations
            doc.metadata["source"] = filename

            # Normalize page numbers: LangChain PyPDFLoader uses 0-based indexing
            if "page" in doc.metadata:
                # Convert 0-indexed page to human-friendly 1-indexed page
                doc.metadata["page"] = int(doc.metadata["page"]) + 1

        logger.info(
            f"Successfully loaded {len(documents)} section(s) from {filename} [hash: {file_hash[:8]}...]"
        )
        return documents

    except Exception as e:
        logger.error(f"Error loading document {filename}: {e}", exc_info=True)
        raise
