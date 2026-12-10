import os
from dataclasses import dataclass
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    def load_dotenv():
        pass
    load_dotenv()

@dataclass
class Settings:
    """
    Configuration settings for the Enterprise RAG Knowledge Assistant.
    Values are loaded from environment variables with sensible defaults.
    """
    # LLM Settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "llama3")
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", 0.1))
    
    # Embedding Settings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # Text Chunking Settings
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 200))
    
    # Retrieval Settings
    TOP_K: int = int(os.getenv("TOP_K", 4))
    RELEVANCE_THRESHOLD: float = float(os.getenv("RELEVANCE_THRESHOLD", 0.3))
    
    # Directory Settings
    VECTOR_DB_DIR: str = os.getenv("VECTOR_DB_DIR", "./vectorstore")
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "./data/uploads")
    PROCESSED_DIR: str = os.getenv("PROCESSED_DIR", "./data/processed")

settings = Settings()
