"""
Enterprise RAG Knowledge Assistant - Streamlit Application
===========================================================
A production-grade, portfolio-ready Streamlit application implementing
an end-to-end Retrieval-Augmented Generation (RAG) system.

Architecture:
    User Question
         ↓
    Streamlit Chat UI (with conversation history)
         ↓
    Document Ingestion Pipeline (Upload → Validate → Deduplicate → Chunk → Embed)
         ↓
    Persistent Vector Database (ChromaDB)
         ↓
    Semantic Retrieval (Cosine Similarity Search + Relevance Thresholding)
         ↓
    Context Assembly & Hallucination Guard
         ↓
    Enterprise Grounded Prompting
         ↓
    Local LLM Generation (Ollama Llama 3.x)
         ↓
    Verified Answer with Exact Source Citations (Document & Page)
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Any

import streamlit as st

# Ensure project root is on the path so 'config' and 'src' modules resolve cleanly
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.document_loader import load_documents, compute_file_sha256
from src.text_splitter import split_documents
from src.embeddings import get_embeddings
from src.vector_store import (
    add_documents,
    check_db_exists,
    delete_database,
    get_document_count,
    get_indexed_files_summary,
    check_file_status,
    remove_file,
)
from src.rag_pipeline import RAGPipeline
from src.llm import check_llm_availability

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt"}

# ---------------------------------------------------------------------------
# Streamlit Page Setup (must be the first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise RAG Knowledge Assistant",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Cached Resources (Initialized once across browser sessions)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing Embedding Model...")
def get_cached_embeddings():
    """Initializes and caches the dense sentence-transformers embedding model."""
    return get_embeddings()


@st.cache_resource(show_spinner="Initializing RAG Pipeline & LLM...")
def get_cached_pipeline():
    """Initializes and caches the RAG orchestration pipeline."""
    return RAGPipeline()


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "upload_history" not in st.session_state:
    st.session_state.upload_history = []


# ---------------------------------------------------------------------------
# Helper Utility Functions
# ---------------------------------------------------------------------------
def format_file_size(size_bytes: int) -> str:
    """Formats bytes into human-readable size string."""
    for unit in ("B", "KB", "MB", "GB"):
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"


def get_conversation_context(window_size: int = 6) -> str:
    """Formats recent turns from session_state as a clean chat history string."""
    if not st.session_state.messages:
        return ""
    recent = st.session_state.messages[-window_size:]
    lines = []
    for msg in recent:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def process_uploaded_files(uploaded_files) -> None:
    """
    Ingestion pipeline:
    1. Validates file extension
    2. Computes SHA-256 hash for duplicate detection
    3. Handles:
       - Duplicate: Skips embedding generation, informs user
       - Modified: Replaces old chunks with updated version
       - New: Loads, chunks, embeds, and stores in ChromaDB
    """
    if not uploaded_files:
        st.warning("Please select at least one document to upload.")
        return

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

    for uploaded_file in uploaded_files:
        filename = uploaded_file.name
        _, ext = os.path.splitext(filename)
        ext = ext.lower()

        # 1. Extension Validation
        if ext not in ALLOWED_EXTENSIONS:
            st.error(
                f"❌ **{filename}**: Unsupported file type '{ext}'. "
                f"Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )
            continue

        # Save uploaded file to data/uploads/
        dest_path = os.path.join(settings.UPLOAD_DIR, filename)
        try:
            file_bytes = uploaded_file.getvalue()
            if len(file_bytes) == 0:
                st.error(f"❌ **{filename}** is empty (0 bytes). Skipping.")
                continue

            with open(dest_path, "wb") as f:
                f.write(file_bytes)
        except Exception as e:
            st.error(f"❌ Could not save {filename}: {e}")
            logger.error(f"Error saving {filename}: {e}", exc_info=True)
            continue

        # 2. SHA-256 Hash Duplicate Detection
        file_hash = compute_file_sha256(dest_path)
        doc_status = check_file_status(filename, file_hash)

        if doc_status == "already_indexed":
            st.info(
                f"ℹ️ **{filename}** is already indexed with identical content "
                f"(SHA-256: `{file_hash[:10]}...`). Duplicate detected; skipping embeddings."
            )
            continue

        with st.spinner(f"Indexing **{filename}**..."):
            try:
                # If modified version of existing document, remove old chunks first
                if doc_status == "modified":
                    st.info(f"🔄 **{filename}** was modified. Updating existing index...")
                    remove_file(filename)

                # Step 1: Load Document
                docs = load_documents(dest_path)
                if not docs:
                    st.warning(f"⚠️ No text could be extracted from **{filename}**.")
                    continue

                # Step 2: Chunk Document
                chunks = split_documents(docs)
                if not chunks:
                    st.warning(f"⚠️ Document **{filename}** produced zero text chunks.")
                    continue

                # Step 3: Embed & Store in ChromaDB
                result = add_documents(chunks)
                added = result.get("added", 0)
                skipped = result.get("skipped", 0)

                st.session_state.upload_history.append({
                    "filename": filename,
                    "type": ext.lstrip("."),
                    "size": uploaded_file.size,
                    "chunks": added,
                    "status": "Success",
                })

                st.success(
                    f"✅ **{filename}** indexed successfully! "
                    f"({added} chunks created, {skipped} internal duplicates skipped)"
                )
                logger.info(f"Indexed {filename}: {added} chunks added.")

            except Exception as exc:
                st.error(f"❌ Failed to index **{filename}**: {exc}")
                logger.error(f"Failed to index {filename}: {exc}", exc_info=True)


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("🏢 Knowledge Base")
    st.markdown("Enterprise document repository and RAG indexing management.")

    # 1. Document Upload Section
    st.subheader("📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload company documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT. Metadata and page numbers are preserved.",
    )

    if uploaded_files:
        st.caption("Selected files:")
        for uf in uploaded_files:
            st.markdown(f"- `{uf.name}` ({format_file_size(uf.size)})")

    if st.button("🚀 Index Documents", type="primary", use_container_width=True):
        process_uploaded_files(uploaded_files)

    st.divider()

    # 2. Knowledge Base Statistics
    st.subheader("📊 Database Statistics")
    db_ready = check_db_exists()
    total_chunks = get_document_count() if db_ready else 0
    indexed_files = get_indexed_files_summary() if db_ready else []

    col1, col2 = st.columns(2)
    col1.metric("Total Chunks", total_chunks)
    col2.metric("Indexed Docs", len(indexed_files))

    # Database Maintenance Controls
    col_rebuild, col_clear = st.columns(2)
    with col_rebuild:
        if st.button("🔄 Rebuild DB", use_container_width=True, help="Clear database and re-index uploaded files"):
            with st.spinner("Rebuilding knowledge base..."):
                delete_database()
                st.cache_resource.clear()
                # Re-index all files currently in data/uploads/
                if os.path.exists(settings.UPLOAD_DIR):
                    files_in_dir = [
                        os.path.join(settings.UPLOAD_DIR, f)
                        for f in os.listdir(settings.UPLOAD_DIR)
                        if os.path.isfile(os.path.join(settings.UPLOAD_DIR, f))
                        and os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS
                    ]
                    rebuilt_count = 0
                    for fpath in files_in_dir:
                        try:
                            d = load_documents(fpath)
                            c = split_documents(d)
                            add_documents(c)
                            rebuilt_count += 1
                        except Exception as e:
                            logger.error(f"Error rebuilding {fpath}: {e}")
                    st.success(f"Rebuilt vector store with {rebuilt_count} documents!")
                else:
                    st.success("Vector store reset.")
                st.rerun()

    with col_clear:
        if st.button("🗑️ Clear DB", use_container_width=True, help="Delete all indexed vectors"):
            with st.spinner("Deleting database..."):
                delete_database()
                st.cache_resource.clear()
                st.session_state.upload_history = []
                st.success("Database cleared!")
                st.rerun()

    st.divider()

    # 3. Document Management Section
    st.subheader("📄 Indexed Documents")
    if indexed_files:
        for item in indexed_files:
            st.markdown(
                f"✅ **{item['filename']}**  \n"
                f"<small style='color: gray;'>Type: {item['file_type'].upper()} | "
                f"Chunks: {item['chunks']}</small>",
                unsafe_allow_html=True,
            )
    else:
        st.info("No documents indexed yet. Upload files above to build your knowledge base.")

    st.divider()

    # 4. Read-Only System Configuration
    st.subheader("⚙️ System Configuration")
    st.markdown(
        f"""
| Parameter | Current Value |
|:---|:---|
| **LLM Provider** | `{settings.LLM_PROVIDER}` |
| **LLM Model** | `{settings.LLM_MODEL}` |
| **Embedding Model** | `{settings.EMBEDDING_MODEL.split('/')[-1]}` |
| **Chunk Size** | `{settings.CHUNK_SIZE} chars` |
| **Chunk Overlap** | `{settings.CHUNK_OVERLAP} chars` |
| **Top K Retrieved** | `{settings.TOP_K}` |
| **Min Relevance** | `{settings.RELEVANCE_THRESHOLD}` |
"""
    )

    # Provider Status Health Check
    llm_status = check_llm_availability()
    if llm_status["available"]:
        st.success(f"🟢 {llm_status['message']}")
    else:
        st.warning(f"🟡 {llm_status['message']}")


# ═══════════════════════════════════════════════════════════════════════════
# MAIN CONTENT AREA - Chat Interface
# ═══════════════════════════════════════════════════════════════════════════
st.title("Enterprise RAG Knowledge Assistant")
st.markdown("Ask questions about your company knowledge base.")

# Render previous chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Source Documents & Pages", expanded=False):
                for idx, src in enumerate(msg["sources"], 1):
                    fname = src.get("filename", "Unknown")
                    page = src.get("page")
                    score = src.get("relevance_score")

                    page_text = f" — **Page {page}**" if page not in (None, "N/A") else ""
                    score_text = f" *(relevance: {score})*" if score is not None else ""
                    st.markdown(f"**{idx}.** `{fname}`{page_text}{score_text}")

# Main Chat Input
if prompt := st.chat_input("Ask a question about company policies, benefits, security..."):
    # Guard against empty questions
    if not prompt.strip():
        st.warning("Please enter a question.")
    elif not check_db_exists() or get_document_count() == 0:
        st.warning(
            "⚠️ The knowledge base is currently empty. "
            "Please upload and index documents using the sidebar first."
        )
    else:
        # Append and display user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Assistant generation
        with st.chat_message("assistant"):
            with st.spinner("Searching company documents and generating answer..."):
                pipeline = get_cached_pipeline()
                history_context = get_conversation_context()

                try:
                    response_data = pipeline.answer_question(
                        question=prompt,
                        chat_history=history_context,
                    )

                    answer = response_data.get("answer", "No answer could be generated.")
                    sources = response_data.get("sources", [])

                    st.markdown(answer)

                    # Display Source Citations
                    if sources:
                        with st.expander("📚 Source Documents & Pages", expanded=True):
                            for idx, src in enumerate(sources, 1):
                                fname = src.get("filename", "Unknown")
                                page = src.get("page")
                                score = src.get("relevance_score")

                                page_text = (
                                    f" — **Page {page}**"
                                    if page not in (None, "N/A")
                                    else ""
                                )
                                score_text = (
                                    f" *(relevance: {score})*"
                                    if score is not None
                                    else ""
                                )
                                st.markdown(f"**{idx}.** `{fname}`{page_text}{score_text}")

                    # Store in conversation history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                except Exception as e:
                    logger.error(f"Error answering question: {e}", exc_info=True)
                    error_msg = (
                        "An unexpected error occurred while generating the answer. "
                        "Please check server logs for details."
                    )
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                        "sources": [],
                    })
