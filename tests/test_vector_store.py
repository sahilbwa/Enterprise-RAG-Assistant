"""
Unit Tests for Vector Store Module
==================================
Tests:
- SHA-256 hash generation for duplicate detection
- Duplicate chunk skipping in add_documents
- File status detection ('new', 'already_indexed', 'modified')
- Removal of modified file chunks prior to re-indexing
- Database deletion and reset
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
from src.vector_store import (
    _compute_hash,
    check_db_exists,
    check_file_status,
    add_documents,
    remove_file,
    delete_database,
)


class TestVectorStore(unittest.TestCase):
    """Test suite for Chroma vector store operations and duplicate detection."""

    def test_compute_hash_consistency(self):
        """Test that identical text produces the identical SHA-256 hash."""
        text1 = "Enterprise Leave Policy 2026"
        text2 = "Enterprise Leave Policy 2026"
        text3 = "Enterprise Leave Policy 2027"

        hash1 = _compute_hash(text1)
        hash2 = _compute_hash(text2)
        hash3 = _compute_hash(text3)

        self.assertEqual(hash1, hash2)
        self.assertNotEqual(hash1, hash3)
        self.assertEqual(len(hash1), 64)  # 256 bits = 64 hex characters

    @patch("src.vector_store.check_db_exists")
    def test_check_file_status_new_when_no_db(self, mock_exists):
        """Test that files are marked 'new' when no database exists."""
        mock_exists.return_value = False
        status = check_file_status("HR_Policy.txt", "dummyhash123")
        self.assertEqual(status, "new")

    @patch("src.vector_store.load_vector_store")
    @patch("src.vector_store.check_db_exists")
    def test_check_file_status_already_indexed(self, mock_exists, mock_load):
        """Test that identical file hash returns 'already_indexed'."""
        mock_exists.return_value = True
        mock_vs = MagicMock()
        mock_vs.get.return_value = {
            "metadatas": [
                {"filename": "HR_Policy.txt", "file_hash": "abc123hash"},
                {"filename": "Security.txt", "file_hash": "xyz789hash"},
            ]
        }
        mock_load.return_value = mock_vs

        # Same filename and same hash -> already_indexed
        status = check_file_status("HR_Policy.txt", "abc123hash")
        self.assertEqual(status, "already_indexed")

    @patch("src.vector_store.load_vector_store")
    @patch("src.vector_store.check_db_exists")
    def test_check_file_status_modified(self, mock_exists, mock_load):
        """Test that same filename with modified hash returns 'modified'."""
        mock_exists.return_value = True
        mock_vs = MagicMock()
        mock_vs.get.return_value = {
            "metadatas": [
                {"filename": "HR_Policy.txt", "file_hash": "old_hash_v1"},
            ]
        }
        mock_load.return_value = mock_vs

        # Same filename but updated hash -> modified
        status = check_file_status("HR_Policy.txt", "new_hash_v2")
        self.assertEqual(status, "modified")

    @patch("src.vector_store.load_vector_store")
    @patch("src.vector_store.check_db_exists")
    def test_add_documents_skips_duplicate_chunks(self, mock_exists, mock_load):
        """Test that chunks whose hashes already exist in the DB are skipped."""
        mock_exists.return_value = True
        mock_vs = MagicMock()
        # Pretend chunk 1 is already in the database
        chunk1_hash = _compute_hash("Existing chunk content")
        mock_vs.get.return_value = {
            "metadatas": [{"chunk_hash": chunk1_hash}]
        }
        mock_load.return_value = mock_vs

        doc1 = Document(page_content="Existing chunk content", metadata={})
        doc2 = Document(page_content="Brand new unique chunk content", metadata={})

        result = add_documents([doc1, doc2])

        self.assertEqual(result["added"], 1)
        self.assertEqual(result["skipped"], 1)
        mock_vs.add_documents.assert_called_once()

    @patch("src.vector_store.load_vector_store")
    @patch("src.vector_store.check_db_exists")
    def test_remove_file_deletes_matching_ids(self, mock_exists, mock_load):
        """Test that remove_file finds and deletes chunk IDs for a file."""
        mock_exists.return_value = True
        mock_vs = MagicMock()
        mock_vs.get.return_value = {
            "ids": ["id-1", "id-2", "id-3"],
            "metadatas": [
                {"filename": "Target.pdf"},
                {"filename": "Other.pdf"},
                {"filename": "Target.pdf"},
            ],
        }
        mock_load.return_value = mock_vs

        deleted = remove_file("Target.pdf")

        self.assertEqual(deleted, 2)
        mock_vs.delete.assert_called_once_with(ids=["id-1", "id-3"])


if __name__ == "__main__":
    unittest.main()

