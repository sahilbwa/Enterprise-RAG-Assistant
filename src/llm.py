"""
LLM Integration Layer
=====================
Provides a modular abstraction layer for Large Language Models.

Supported Providers:
    - Ollama (Default: free, local execution, private)
    - OpenAI (Extensible via OPENAI_API_KEY environment variable)

Design:
    The factory function `get_llm()` reads the configured provider and instantiates
    the appropriate LangChain BaseChatModel. The rest of the RAG pipeline is completely
    decoupled from the underlying model provider.
"""

import os
import logging
from typing import Dict, Any, Optional
try:
    from langchain_core.language_models.chat_models import BaseChatModel
except ImportError:
    class BaseChatModel:  # type: ignore
        pass
from config import settings

logger = logging.getLogger(__name__)


def get_llm() -> BaseChatModel:
    """
    Factory function to initialize and return the configured LLM.

    Returns:
        BaseChatModel: An instantiated LangChain chat model.

    Raises:
        ValueError: If an unsupported LLM provider is specified.
        RuntimeError: If the model provider client fails to initialize.
    """
    provider = settings.LLM_PROVIDER.lower().strip()

    try:
        if provider == "ollama":
            from langchain_ollama import ChatOllama

            logger.info(
                f"Initializing Ollama LLM: model='{settings.LLM_MODEL}', "
                f"base_url='{settings.OLLAMA_BASE_URL}', "
                f"temperature={settings.LLM_TEMPERATURE}"
            )
            return ChatOllama(
                model=settings.LLM_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                temperature=settings.LLM_TEMPERATURE,
            )

        elif provider == "openai":
            # Optional OpenAI integration: requires 'langchain-openai' package
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY environment variable is missing. "
                    "Please set OPENAI_API_KEY in your .env file."
                )
            try:
                from langchain_openai import ChatOpenAI
            except ImportError:
                raise ImportError(
                    "To use OpenAI, please install langchain-openai: pip install langchain-openai"
                )

            logger.info(f"Initializing OpenAI LLM: model='{settings.LLM_MODEL}'")
            return ChatOpenAI(
                model=settings.LLM_MODEL,
                temperature=settings.LLM_TEMPERATURE,
                api_key=api_key,
            )

        else:
            supported = ["ollama", "openai"]
            raise ValueError(
                f"Unsupported LLM provider: '{provider}'. Supported providers: {supported}"
            )

    except Exception as e:
        logger.error(f"Failed to initialize LLM provider '{provider}': {e}", exc_info=True)
        raise


def check_llm_availability() -> Dict[str, Any]:
    """
    Verifies if the configured LLM provider service is reachable.

    Returns:
        Dict[str, Any]:
            {
                "available": bool,
                "provider": str,
                "model": str,
                "message": str
            }
    """
    provider = settings.LLM_PROVIDER.lower().strip()

    if provider == "ollama":
        try:
            import urllib.request
            import json

            # Check Ollama tags endpoint
            req = urllib.request.Request(
                f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags",
                headers={"User-Agent": "EnterpriseRAG/1.0"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", [])]

                # Check if configured model is pulled
                model_base = settings.LLM_MODEL.split(":")[0]
                matching = [m for m in models if model_base in m]

                if matching:
                    return {
                        "available": True,
                        "provider": "ollama",
                        "model": settings.LLM_MODEL,
                        "message": f"Connected to Ollama. Model '{settings.LLM_MODEL}' is ready.",
                    }
                else:
                    return {
                        "available": False,
                        "provider": "ollama",
                        "model": settings.LLM_MODEL,
                        "message": (
                            f"Ollama is running, but model '{settings.LLM_MODEL}' was not found. "
                            f"Please run: `ollama pull {settings.LLM_MODEL}`"
                        ),
                    }
        except Exception as e:
            return {
                "available": False,
                "provider": "ollama",
                "model": settings.LLM_MODEL,
                "message": (
                    f"Cannot connect to Ollama at {settings.OLLAMA_BASE_URL}. "
                    "Please ensure Ollama is installed and running (`ollama serve`)."
                ),
            }

    elif provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {
                "available": False,
                "provider": "openai",
                "model": settings.LLM_MODEL,
                "message": "OPENAI_API_KEY is not set in environment or .env file.",
            }
        return {
            "available": True,
            "provider": "openai",
            "model": settings.LLM_MODEL,
            "message": f"OpenAI configured for model '{settings.LLM_MODEL}'.",
        }

    return {
        "available": False,
        "provider": provider,
        "model": settings.LLM_MODEL,
        "message": f"Unknown provider: {provider}",
    }
