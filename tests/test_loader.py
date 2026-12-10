"""
Unit Tests for Document Loading Module
======================================
Tests:
- Loading a valid TXT document
- Preserving enriched metadata (source, filename, file_type, file_hash)
- Raising ValueError on unsupported file extensions
- Raising FileNotFoundError on missing files
"""

import os
import sys
import tempfile
import unittest

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.document_loader import load_documents, compute_file_sha256


class TestDocumentLoader(unittest.TestCase):
    """Test suite for document loading and metadata extraction."""

    def setUp(self):
        # Create a temporary valid text document
        self.temp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        )
        self.temp_file.write(
            "Meridian Technologies Employee Leave Policy.\n"
            "Employees receive 24 days of paid annual leave per year.\n"
            "Unused leave of up to 5 days can be carried over."
        )
        self.temp_file.close()

    def tearDown(self):
        if os.path.exists(self.temp_file.name):
            os.remove(self.temp_file.name)

    def test_load_valid_txt_file(self):
        """Test that a valid TXT file is loaded and content matches."""
        docs = load_documents(self.temp_file.name)
        self.assertGreater(len(docs), 0)
        self.assertIn("24 days of paid annual leave", docs[0].page_content)

    def test_metadata_preservation(self):
        """Test that metadata fields (source, filename, file_type, file_hash) are present."""
        docs = load_documents(self.temp_file.name)
        self.assertGreater(len(docs), 0)
        meta = docs[0].metadata

        self.assertIn("filename", meta)
        self.assertEqual(meta["filename"], os.path.basename(self.temp_file.name))

        self.assertIn("file_type", meta)
        self.assertEqual(meta["file_type"], "txt")

        self.assertIn("file_hash", meta)
        expected_hash = compute_file_sha256(self.temp_file.name)
        self.assertEqual(meta["file_hash"], expected_hash)

        self.assertIn("source", meta)
        self.assertEqual(meta["source"], os.path.basename(self.temp_file.name))

    def test_invalid_extension_raises_error(self):
        """Test that an unsupported extension raises ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            f.write(b"unsupported content")
            bad_path = f.name

        try:
            with self.assertRaises(ValueError):
                load_documents(bad_path)
        finally:
            if os.path.exists(bad_path):
                os.remove(bad_path)

    def test_missing_file_raises_error(self):
        """Test that attempting to load a non-existent file raises FileNotFoundError."""
        with self.assertRaises(FileNotFoundError):
            load_documents("/non/existent/path/policy.pdf")


if __name__ == "__main__":
    unittest.main()
