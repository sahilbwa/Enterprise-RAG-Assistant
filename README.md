# Enterprise RAG Knowledge Assistant

An end-to-end, production-style **Enterprise Retrieval-Augmented Generation (RAG) Knowledge Assistant** built from scratch with Python, LangChain, ChromaDB, Sentence-Transformers, and Streamlit.

This application allows enterprise teams to upload proprietary documents (PDF, DOCX, TXT), index them into a persistent local vector database with SHA-256 duplicate detection, and query them through a conversational chat interface with strict grounding, hallucination protection, and exact source citations (including document names, page numbers, and cosine relevance scores).

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Document Ingestion Pipeline"]
        A["Company Documents (PDF, DOCX, TXT)"] --> B["Document Loader (src/document_loader.py)"]
        B -->|Extract Text & Enrich Metadata| C["SHA-256 Deduplication Check"]
        C -->|Skip Duplicates / Update Modified| D["Recursive Character Splitter (src/text_splitter.py)"]
        D -->|Chunks with Preserved Metadata| E["Embedding Model (all-MiniLM-L6-v2)"]
        E -->|Dense Numerical Vectors| F[("Persistent Vector DB (ChromaDB)")]
    end

    subgraph QueryFlow["2. Semantic Retrieval & Generation"]
        U["User via Streamlit Chat"] --> Q["User Question"]
        Q --> QE["Question Embedding (all-MiniLM-L6-v2)"]
        QE --> SR["Semantic Similarity Search (Cosine)"]
        F <-->|Top-K Search| SR
        SR --> TF{"Relevance Threshold Guard (score >= 0.3)"}
        TF -->|Below Threshold| HG["Anti-Hallucination Fallback (No LLM Call)"]
        TF -->|Passes Threshold| CA["Context Assembler + Chat History"]
        CA --> EP["Enterprise System Prompt (src/prompts.py)"]
        EP --> LLM["Local LLM (Ollama Llama 3.x)"]
        LLM --> ANS["Grounded Answer + Exact Citations"]
        HG --> UI["Streamlit UI (app.py)"]
        ANS --> UI
    end
```

---

## ✨ Key Features

- **Multi-Format Ingestion**: Supports `.pdf`, `.docx`, `.doc`, and `.txt` files with automated format detection and metadata enrichment.
- **SHA-256 Duplicate Detection**: Computes cryptographic hashes of files and chunks. Exact duplicates bypass re-embedding; modified documents trigger automatic chunk replacement.
- **Persistent Vector Database**: Stores embeddings locally in `vectorstore/` via ChromaDB so vectors persist across application restarts.
- **Configurable Semantic Retrieval**: Retrieves the top-K most relevant chunks using cosine similarity search.
- **Hallucination Protection**: Enforces a relevance threshold (`RELEVANCE_THRESHOLD=0.3`). If retrieved chunks are not sufficiently relevant, the system immediately returns a standard notice rather than risking LLM hallucination.
- **Exact Source Citations**: Every generated answer displays the source documents, page numbers (for PDFs), and relevance scores.
- **Local & Private LLM**: Uses [Ollama](https://ollama.com/) with models such as `llama3`, ensuring zero API costs and full data privacy. Extensible to OpenAI via environment variables.
- **Conversational Memory**: Session-level conversation history allows contextual follow-up questions while maintaining the retrieved documents as the primary source of truth.
- **Interactive Streamlit UI**:
  - Sidebar for document upload, real-time statistics, database rebuild/clear controls, and read-only configuration view.
  - Document management listing showing indexed files, file types, and chunk counts.
  - Expandable source citation panels under each assistant response.

---

## 📁 Project Structure

```text
enterprise-rag-assistant/
│
├── app.py                     # Streamlit frontend with chat interface & sidebar controls
├── config.py                  # Typed configuration system using python-dotenv
├── requirements.txt           # Production package dependencies
├── README.md                  # Comprehensive documentation and architecture guide
├── .env.example               # Template environment configuration file
├── .gitignore                 # Git ignore rules for virtual environments, DB, and data
│
├── data/
│   ├── uploads/               # Local staging directory for uploaded enterprise files
│   └── processed/             # Directory for processed document artifacts
│
├── vectorstore/               # Persistent ChromaDB storage directory
│
├── src/
│   ├── __init__.py            # Package initializer
│   ├── document_loader.py     # Multi-format document loader with SHA-256 hashing
│   ├── text_splitter.py       # Recursive character chunking with metadata preservation
│   ├── embeddings.py          # Singleton sentence-transformers embedding manager
│   ├── vector_store.py        # ChromaDB operations, duplicate detection, and lifecycle
│   ├── retriever.py           # Semantic similarity search with score thresholding
│   ├── llm.py                 # LLM provider factory (Ollama default, OpenAI ready)
│   ├── prompts.py             # Enterprise RAG prompt templates and grounding rules
│   └── rag_pipeline.py        # End-to-end RAG orchestrator class
│
├── tests/
│   ├── __init__.py            # Tests package initializer
│   ├── test_loader.py         # Tests for document loading, formats, and metadata
│   ├── test_text_splitter.py  # Tests for chunk generation and metadata preservation
│   ├── test_embeddings.py     # Tests for embedding vector shapes and interface
│   ├── test_retriever.py      # Tests for similarity search, thresholds, and class wrapper
│   ├── test_rag.py            # Tests for structured output, anti-hallucination, and errors
│   └── test_vector_store.py   # Tests for duplicate hashing, file status, and deletion
│
└── sample_documents/          # Fictional enterprise policies for testing
    ├── HR_Policy.txt          # Annual leave, sick leave, benefits, parental leave
    ├── Security_Policy.txt    # Password complexity, encryption, MFA, lost laptop rules
    └── Employee_Handbook.txt  # Core values, learning budget, reviews, code of conduct
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.com/) installed on your machine

### 1. Set Up Virtual Environment

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy the example configuration file to create your active `.env`:
```bash
cp .env.example .env
```

Default settings in `.env`:
```env
LLM_PROVIDER=ollama
LLM_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434
LLM_TEMPERATURE=0.1
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=4
RELEVANCE_THRESHOLD=0.3
VECTOR_DB_DIR=./vectorstore
UPLOAD_DIR=./data/uploads
PROCESSED_DIR=./data/processed
# OPENAI_API_KEY=your-key-here
```

### 4. Ollama Setup

1. Download and install Ollama from [ollama.com](https://ollama.com/download).
2. Start the Ollama background daemon:
   ```bash
   ollama serve
   ```
3. Pull the target model (in a separate terminal):
   ```bash
   ollama pull llama3
   ```
   *(Alternative models such as `llama3.1`, `mistral`, or `phi3` can also be used by changing `LLM_MODEL` in your `.env`)*.

---

## 🚀 Running the Application

Launch the Streamlit interface:
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

---

## 🧪 Running the Test Suite

Run the full automated test suite with Python's built-in test runner:
```bash
python3 -m unittest discover tests
```

Or with `pytest` if installed:
```bash
pytest tests/ -v
```

All 25 unit tests validate:
1. Document loading, metadata preservation, and error handling.
2. Recursive text chunking and overlap consistency.
3. Dense vector embedding generation.
4. Semantic similarity search and threshold filtering.
5. Anti-hallucination fallback and input validation (empty question check).
6. SHA-256 duplicate detection, document status tracking, and chunk deletion.

---

## 🧠 How RAG Works: Concept Guide

```text
Traditional LLM:
User Question ───────────────────────────────► LLM ──► Answer (May hallucinate outdated or fictional facts)

Enterprise RAG:
User Question ──► Vector Search in Company DB ──► Relevant Passages ──► LLM + Strict Grounding ──► Verifiable Answer + Citations
```

1. **Document Ingestion**:
   Unstructured enterprise documents (e.g., PDF employee handbooks) are parsed and split into overlapping text chunks (e.g., 1000 characters with 200 characters overlap) so each chunk represents a single coherent policy or concept.

2. **Vector Embeddings**:
   Each chunk is passed through a dense embedding model (`sentence-transformers/all-MiniLM-L6-v2`), converting text into a 384-dimensional vector where semantic relationships are captured numerically.

3. **Persistent Vector Storage**:
   Vectors and chunk metadata are saved to disk in ChromaDB. Identical chunks are deduplicated via SHA-256 hashing.

4. **Semantic Retrieval**:
   When a user submits a query (e.g., *"How many annual leaves can I take?"*), the query is transformed into the same vector space. ChromaDB performs a cosine similarity search to retrieve the Top-K closest chunks.

5. **Hallucination Protection**:
   Retrieved chunks are filtered against a minimum relevance score threshold. If no chunks meet the threshold, the system immediately returns an informational message without querying the LLM.

6. **Context Construction & Prompt Engineering**:
   Passing chunks are assembled into an enterprise-grade prompt instructing the LLM to answer strictly from the retrieved excerpts, cite document sources, and refrain from inventing details.

7. **Source Attribution**:
   The response is returned along with the exact source documents and page numbers used to produce the answer.

---

## 💡 Example Queries (Using Sample Documents)

The repository includes realistic, fictional sample documents in `sample_documents/`:
- `HR_Policy.txt`
- `Security_Policy.txt`
- `Employee_Handbook.txt`

### Questions that SHOULD be answered from the Knowledge Base:
- *"How many annual leaves can an employee take?"*  
  *(Answer: 24 days per year, with up to 5 days carried over — Source: `HR_Policy.txt`)*
- *"What is the company's remote work policy?"*  
  *(Answer: Eligible after 6 months, up to 3 days per week remote — Source: `HR_Policy.txt`)*
- *"What are the password requirements?"*  
  *(Answer: Minimum 12 characters, uppercase, lowercase, number, special character, 90-day rotation — Source: `Security_Policy.txt`)*
- *"What should an employee do if their laptop is lost?"*  
  *(Answer: Report to IT Security within 24 hours — Source: `Security_Policy.txt`)*
- *"What is the annual learning budget for professional development?"*  
  *(Answer: $2,000 per employee annually — Source: `Employee_Handbook.txt`)*

### Questions that should trigger Anti-Hallucination Fallback:
- *"What is the company's policy for international relocation?"*  
  *(Answer: "I couldn't find enough relevant information in the company knowledge base to answer this question.")*

---

## 🔮 Future Architecture Enhancements

- **Hybrid Retrieval (Dense + Sparse)**: Combine dense semantic search (ChromaDB) with sparse lexical search (BM25) using Reciprocal Rank Fusion (RRF) for enhanced acronym and identifier matching.
- **Cross-Encoder Reranking**: Integrate models like `bge-reranker-large` to re-score candidate chunks before LLM context construction.
- **Role-Based Access Control (RBAC)**: Enforce user permission levels in vector metadata so users only retrieve documents they are authorized to view.
- **Cloud Vector Storage**: Migrate from local ChromaDB to distributed cloud vector databases (e.g., Pinecone, Qdrant, Milvus) for horizontal scale.
- **Automated RAG Evaluation**: Incorporate frameworks like RAGAS or TruLens to continuously track context precision, context recall, faithfulness, and answer relevance.
- **Document Versioning**: Track document revisions and archive historical vectors automatically upon re-upload.

---

## 📜 License & Disclaimers

- Sample policy documents located in `sample_documents/` are fictional and created solely for demonstration purposes.
- Released under the MIT License.
