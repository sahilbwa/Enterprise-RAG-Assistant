"""
Unit Tests for Text Splitter Module
===================================
Tests:
- Chunking long document text into multiple chunks
- Preserving document metadata across all generated chunks
- Edge case handling with empty documents
"""

import os
import sys
import unittest

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.document_loader import Document
from src.text_splitter import split_documents


class TestTextSplitter(unittest.TestCase):
    """Test suite for document text chunking."""

    def test_document_produces_multiple_chunks(self):
        """Test that text longer than chunk_size is divided into multiple chunks."""
        # Create a document with ~1500 characters
        long_content = (
            "Section 1: Working Hours and Overtime.\n"
            "Employees are expected to work 40 hours per week from 9 AM to 6 PM. "
            "Flexible work arrangements must be approved by the management. "
            * 15
        )
        doc = Document(
            page_content=long_content,
            metadata={"source": "HR_Policy.txt", "filename": "HR_Policy.txt", "file_type": "txt"},
        )

        chunks = split_documents([doc], chunk_size=300, chunk_overlap=50)

        self.assertGreater(len(chunks), 1, "Expected text to be split into multiple chunks.")
        for chunk in chunks:
            self.assertLessEqual(
                len(chunk.page_content), 350, "Chunk size exceeds maximum threshold."
            )

    def test_metadata_preserved_across_chunks(self):
        """Test that all generated chunks retain the original document metadata."""
        content = "Paragraph 1 about security policies.\n\nParagraph 2 about password rotations."
        doc = Document(
            page_content=content,
            metadata={
                "source": "Security.pdf",
                "filename": "Security.pdf",
                "page": 2,
                "file_type": "pdf",
                "file_hash": "dummyhash123",
            },
        )

        chunks = split_documents([doc], chunk_size=50, chunk_overlap=10)

        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertEqual(chunk.metadata["filename"], "Security.pdf")
            self.assertEqual(chunk.metadata["page"], 2)
            self.assertEqual(chunk.metadata["file_type"], "pdf")
            self.assertEqual(chunk.metadata["file_hash"], "dummyhash123")

    def test_empty_document_list(self):
        """Test that passing an empty list returns an empty list safely."""
        chunks = split_documents([])
        self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main()
