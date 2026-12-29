
import unittest
from unittest.mock import patch

from chroma_retriever import collection
from document_ingestion.document_indexer import index_document_text
from hybrid_retriever import dense_search, bm25_search


class TestDocumentSpecificRetrieval(unittest.TestCase):

    def test_document_filtering(self):

        source_id = "document_filter_test_001"

        text = (
            "orioncrystal document filtering verifies "
            "retrieval from a specific uploaded document. "
            "This document contains unique searchable content."
        )

        fake_embedding = [0.01] * 3072

        try:

            # STEP 1: Index a temporary document.

            with patch(
                "document_ingestion.document_indexer.generate_embeddings",
                return_value=[fake_embedding]
            ):

                indexed = index_document_text(
                    text=text,
                    source_name="filter_test.txt",
                    source_id=source_id,
                    chunk_size=100,
                    overlap=10
                )

            print("\nPASSED: Test document indexed")

            # STEP 2: Test dense retrieval filtering.

            with patch(
                "hybrid_retriever.generate_embeddings",
                return_value=[fake_embedding]
            ):

                dense_results = dense_search(
                    "orioncrystal document filtering",
                    top_k=10,
                    source_id=source_id
                )

            dense_ids = dense_results["ids"][0]

            self.assertIn(
                indexed["chunk_ids"][0],
                dense_ids
            )

            self.assertTrue(
                all(
                    metadata["source_id"] == source_id
                    for metadata in dense_results["metadatas"][0]
                )
            )

            print("PASSED: Dense retrieval respects source_id")

            # STEP 3: Test BM25 retrieval filtering.

            bm25_results = bm25_search(
                "orioncrystal document filtering",
                top_k=10,
                source_id=source_id
            )

            self.assertTrue(bm25_results)

            self.assertTrue(
                all(
                    result["metadata"]["source_id"] == source_id
                    for result in bm25_results
                )
            )

            print("PASSED: BM25 retrieval respects source_id")

        finally:

            # STEP 4: Clean up temporary document.

            collection.delete(
                where={"source_id": source_id}
            )

            print("Temporary test document cleaned up.")


if __name__ == "__main__":
    unittest.main()
