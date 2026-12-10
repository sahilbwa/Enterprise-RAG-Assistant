"""
Unit Tests for RAG Pipeline Module
==================================
Tests:
- Pipeline returns complete answer and structured source citations
- Empty or whitespace query raises ValueError (invalid input validation)
- Hallucination protection: returns fallback message when no documents meet threshold
- Source citations contain filename, page number, and similarity score
- LLM error handling and recovery
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.document_loader import Document
from src.rag_pipeline import RAGPipeline
from src.prompts import NO_CONTEXT_FALLBACK_MESSAGE


class TestRAGPipeline(unittest.TestCase):
    """Test suite for the RAG orchestration pipeline."""

    @patch("src.rag_pipeline.get_llm")
    def setUp(self, mock_get_llm):
        self.mock_llm = MagicMock()
        mock_get_llm.return_value = self.mock_llm
        self.pipeline = RAGPipeline()

    def test_empty_question_raises_value_error(self):
        """Requirement 25: Test that an empty question returns/raises a proper error."""
        with self.assertRaises(ValueError):
            self.pipeline.answer_question("")

        with self.assertRaises(ValueError):
            self.pipeline.answer_question("   \n\t  ")

    @patch("src.rag_pipeline.retrieve_documents")
    def test_answer_question_returns_proper_structure(self, mock_retrieve):
        """Test that answer_question returns dictionary with 'answer' and 'sources'."""
        # Mock retriever response with relevant chunk
        doc = Document(
            page_content="Employees receive 24 days annual leave.",
            metadata={"filename": "HR_Policy.pdf", "page": 4, "source": "HR_Policy.pdf"},
        )
        mock_retrieve.return_value = [(doc, 0.91)]

        # Mock LLM response
        mock_response = MagicMock()
        mock_response.content = "According to HR_Policy.pdf, employees are entitled to 24 annual leave days."
        self.mock_llm.invoke.return_value = mock_response
        self.mock_llm.__or__ = MagicMock(
            return_value=MagicMock(invoke=MagicMock(return_value=mock_response))
        )

        result = self.pipeline.answer_question("How many annual leave days do employees get?")

        self.assertIn("answer", result)
        self.assertIn("sources", result)
        self.assertEqual(result["answer"], mock_response.content)
        self.assertEqual(len(result["sources"]), 1)

        source = result["sources"][0]
        self.assertEqual(source["filename"], "HR_Policy.pdf")
        self.assertEqual(source["page"], 4)
        self.assertEqual(source["relevance_score"], 0.91)

    @patch("src.rag_pipeline.retrieve_documents")
    def test_hallucination_protection_when_no_relevant_docs(self, mock_retrieve):
        """Requirement 21: Test that query with no relevant documents returns fallback without hallucinating."""
        mock_retrieve.return_value = []  # No chunks above threshold

        result = self.pipeline.answer_question("What is the policy for international relocation?")

        self.assertEqual(result["sources"], [])
        self.assertEqual(result["answer"], NO_CONTEXT_FALLBACK_MESSAGE)
        # Verify LLM was NOT invoked, preventing hallucination
        self.mock_llm.invoke.assert_not_called()

    @patch("src.rag_pipeline.retrieve_documents")
    def test_handles_llm_inference_exception(self, mock_retrieve):
        """Test that LLM inference errors are caught and return a polite error message."""
        doc = Document(page_content="Policy excerpt", metadata={"filename": "doc.txt"})
        mock_retrieve.return_value = [(doc, 0.85)]

        # Simulate connection error from Ollama
        self.mock_llm.invoke.side_effect = Exception("Connection refused by Ollama server")
        failing_chain = MagicMock()
        failing_chain.invoke.side_effect = Exception("Connection refused by Ollama server")
        self.mock_llm.__or__ = MagicMock(return_value=failing_chain)

        result = self.pipeline.answer_question("What is the policy?")

        self.assertIn("answer", result)
        self.assertIn("connect", result["answer"].lower())


if __name__ == "__main__":
    unittest.main()
