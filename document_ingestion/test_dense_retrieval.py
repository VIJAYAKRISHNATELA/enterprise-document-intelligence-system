
import unittest
from unittest.mock import patch

from document_ingestion.document_indexer import index_document_text
from chroma_retriever import collection
from hybrid_retriever import dense_search


class TestDenseRetrieval(unittest.TestCase):

    def test_indexed_document_dense_retrieval(self):

        source_id = "dense_retrieval_test_001"

        document_text = (
            "The silvernebula research archive contains "
            "experimental information about neural networks "
            "and deep learning architectures."
        )

        fake_embedding = [0.01] * 3072

        try:
            # STEP 1: Insert into the real ChromaDB collection.
            with patch(
                "document_ingestion.document_indexer.generate_embeddings",
                return_value=[fake_embedding]
            ):
                result = index_document_text(
                    text=document_text,
                    source_name="dense_test.txt",
                    source_id=source_id,
                    chunk_size=100,
                    overlap=10
                )

            self.assertEqual(result["total_chunks"], 1)

            print("PASSED: Test document indexed")

            # STEP 2: Perform real ChromaDB dense search.
            # Query embedding is mocked to avoid API cost.
            with patch(
                "hybrid_retriever.generate_embeddings",
                return_value=[fake_embedding]
            ):
                dense_results = dense_search(
                    "silvernebula research archive"
                )

            retrieved_ids = dense_results["ids"][0]

            self.assertIn(
                result["chunk_ids"][0],
                retrieved_ids
            )

            print("PASSED: Dense retrieval found indexed document")

            # STEP 3: Confirm returned metadata.
            retrieved_metadata = dense_results["metadatas"][0]

            matching_metadata = [
                metadata
                for metadata in retrieved_metadata
                if metadata.get("source_id") == source_id
            ]

            self.assertTrue(matching_metadata)

            print("PASSED: Dense retrieval metadata verified")

        finally:
            collection.delete(
                where={"source_id": source_id}
            )

            print("Temporary test document cleaned up.")


if __name__ == "__main__":
    unittest.main()
