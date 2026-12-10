"""
Unit Tests for Semantic Retriever Module
========================================
Tests:
- Query returns relevant documents and similarity scores
- Returns empty list when vector store does not exist
- Discards chunks below the relevance threshold
- Handles empty or whitespace queries safely
- SemanticRetriever class wrapper integration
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
from src.retriever import retrieve_documents, SemanticRetriever


class TestRetriever(unittest.TestCase):
    """Test suite for semantic similarity retrieval."""

    @patch("src.retriever.check_db_exists")
    def test_returns_empty_when_no_database(self, mock_db_check):
        """Test that retriever safely returns empty list if DB doesn't exist."""
        mock_db_check.return_value = False
        results = retrieve_documents("What is the sick leave policy?")
        self.assertEqual(results, [])

    def test_empty_query_returns_empty(self):
        """Test that an empty or blank query returns an empty list without searching."""
        self.assertEqual(retrieve_documents(""), [])
        self.assertEqual(retrieve_documents("   "), [])

    @patch("src.retriever.load_vector_store")
    @patch("src.retriever.check_db_exists")
    def test_successful_semantic_retrieval(self, mock_db_check, mock_load_vs):
        """Test that query returns relevant documents with similarity scores."""
        mock_db_check.return_value = True

        mock_doc1 = Document(
            page_content="Employees are granted 24 days annual leave.",
            metadata={"filename": "HR_Policy.txt", "source": "HR_Policy.txt"},
        )
        mock_doc2 = Document(
            page_content="Sick leave policy details.",
            metadata={"filename": "HR_Policy.txt", "source": "HR_Policy.txt"},
        )

        mock_vs = MagicMock()
        mock_vs.similarity_search_with_relevance_scores.return_value = [
            (mock_doc1, 0.85),
            (mock_doc2, 0.72),
        ]
        mock_load_vs.return_value = mock_vs

        results = retrieve_documents("annual leave allowance", top_k=2, score_threshold=0.3)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0][0].page_content, mock_doc1.page_content)
        self.assertEqual(results[0][1], 0.85)

    @patch("src.retriever.load_vector_store")
    @patch("src.retriever.check_db_exists")
    def test_relevance_threshold_filtering(self, mock_db_check, mock_load_vs):
        """Test that chunks below score_threshold are filtered out."""
        mock_db_check.return_value = True

        good_doc = Document(page_content="Relevant policy", metadata={})
        irrelevant_doc = Document(page_content="Unrelated text", metadata={})

        mock_vs = MagicMock()
        mock_vs.similarity_search_with_relevance_scores.return_value = [
            (good_doc, 0.88),
            (irrelevant_doc, 0.15),  # Below threshold
        ]
        mock_load_vs.return_value = mock_vs

        results = retrieve_documents("test", top_k=4, score_threshold=0.5)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0].page_content, "Relevant policy")
        self.assertEqual(results[0][1], 0.88)

    @patch("src.retriever.load_vector_store")
    @patch("src.retriever.check_db_exists")
    def test_semantic_retriever_class(self, mock_db_check, mock_load_vs):
        """Test SemanticRetriever object-oriented class wrapper."""
        mock_db_check.return_value = True
        doc = Document(page_content="Test content", metadata={"filename": "doc.txt"})

        mock_vs = MagicMock()
        mock_vs.similarity_search_with_relevance_scores.return_value = [(doc, 0.9)]
        mock_load_vs.return_value = mock_vs

        retriever = SemanticRetriever(top_k=2, score_threshold=0.3)
        docs = retriever.get_relevant_documents("sample query")

        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "Test content")


if __name__ == "__main__":
    unittest.main()
