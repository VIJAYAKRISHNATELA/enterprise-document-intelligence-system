
import unittest
from unittest.mock import patch

from document_ingestion.document_indexer import index_document_text
from chroma_retriever import collection
from hybrid_retriever import bm25_search


class TestDocumentRetrieval(unittest.TestCase):

    def test_indexed_document_retrieval(self):

        source_id = "retrieval_integration_test_001"

        unique_phrase = "zebracrystal quantum archive"

        document_text = (
            "The zebracrystal quantum archive stores "
            "experimental research about quantum systems. "
            "This document is created to test document indexing "
            "and retrieval inside the enterprise document system."
        )

        # Use 3072-dimensional mock vectors.
        # No Gemini embedding API call is made.
        fake_embeddings = [
            [0.01] * 3072
        ]

        try:
            # STEP 1: Index document into REAL ChromaDB.
            with patch(
                "document_ingestion.document_indexer.generate_embeddings",
                return_value=fake_embeddings
            ):

                result = index_document_text(
                    text=document_text,
                    source_name="retrieval_test.txt",
                    source_id=source_id,
                    chunk_size=100,
                    overlap=10
                )

            self.assertEqual(result["total_chunks"], 1)

            print("PASSED: Document inserted into ChromaDB")

            # STEP 2: Verify actual database storage.
            stored = collection.get(
                where={"source_id": source_id},
                include=["documents", "metadatas"]
            )

            self.assertEqual(len(stored["ids"]), 1)
            self.assertIn(
                "zebracrystal",
                stored["documents"][0].lower()
            )

            print("PASSED: Document verified in ChromaDB")

            # STEP 3: Search using existing BM25 retriever.
            results = bm25_search(unique_phrase)

            matching_results = [
                item for item in results
                if item["metadata"].get("source_id") == source_id
            ]

            self.assertTrue(
                matching_results,
                "Newly indexed document was not found by BM25."
            )

            print("PASSED: BM25 retrieved newly indexed document")

        finally:
            # STEP 4: Remove temporary test data.
            collection.delete(
                where={"source_id": source_id}
            )

            print("Temporary test document cleaned up.")


if __name__ == "__main__":
    unittest.main()
