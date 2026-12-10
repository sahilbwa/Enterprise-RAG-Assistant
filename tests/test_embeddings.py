"""
Unit Tests for Embeddings Module
================================
Tests:
- Embedding model initialization interface
- Query embedding generation produces numerical vector
- Document embeddings generation produces list of numerical vectors
- Integration with mock for isolated environment testing
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.embeddings import get_embeddings, embed_text, embed_documents


class TestEmbeddings(unittest.TestCase):
    """Test suite for the embedding generation system."""

    @patch("src.embeddings.HuggingFaceEmbeddings")
    def test_embeddings_initialization(self, mock_hf):
        """Test that HuggingFaceEmbeddings is called with proper arguments."""
        mock_instance = MagicMock()
        mock_hf.return_value = mock_instance

        # Reset singleton instance for isolated test
        import src.embeddings as emb_mod
        emb_mod._embeddings_instance = None

        emb = get_embeddings()
        self.assertIsNotNone(emb)
        mock_hf.assert_called_once()

    @patch("src.embeddings.get_embeddings")
    def test_embed_text_returns_vector(self, mock_get_emb):
        """Test that embed_text returns a list of floats."""
        mock_model = MagicMock()
        # Simulate a 384-dimensional dense vector
        mock_model.embed_query.return_value = [0.123, -0.456, 0.789] * 128
        mock_get_emb.return_value = mock_model

        vector = embed_text("What is the vacation policy?")

        self.assertEqual(len(vector), 384)
        self.assertIsInstance(vector[0], float)
        mock_model.embed_query.assert_called_once_with("What is the vacation policy?")

    @patch("src.embeddings.get_embeddings")
    def test_embed_documents_returns_matrix(self, mock_get_emb):
        """Test that embed_documents returns vectors for each text chunk."""
        mock_model = MagicMock()
        mock_model.embed_documents.return_value = [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
        mock_get_emb.return_value = mock_model

        texts = ["Paragraph 1", "Paragraph 2"]
        vectors = embed_documents(texts)

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 3)
        mock_model.embed_documents.assert_called_once_with(texts)


if __name__ == "__main__":
    unittest.main()

