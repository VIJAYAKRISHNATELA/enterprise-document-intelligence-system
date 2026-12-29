
import unittest
from unittest.mock import patch

from document_ingestion.document_indexer import index_document_text
from chroma_retriever import collection

from hybrid_retriever import (
    dense_search,
    bm25_search,
    reciprocal_rank_fusion,
    rerank_documents
)


class TestHybridRetrieval(unittest.TestCase):

    def test_complete_hybrid_retrieval(self):

        source_id = "hybrid_retrieval_test_001"

        document_text = (
            "The violetcomet research database contains "
            "specialized information about neural networks, "
            "deep learning, and artificial intelligence."
        )

        query = "violetcomet research database"

        fake_embedding = [0.01] * 3072

        try:
            # STEP 1: Index into real ChromaDB.
            with patch(
                "document_ingestion.document_indexer.generate_embeddings",
                return_value=[fake_embedding]
            ):
                indexed = index_document_text(
                    text=document_text,
                    source_name="hybrid_test.txt",
                    source_id=source_id,
                    chunk_size=100,
                    overlap=10
                )

            test_id = indexed["chunk_ids"][0]

            print("\nPASSED: Test document indexed")

            # STEP 2: Dense retrieval.
            with patch(
                "hybrid_retriever.generate_embeddings",
                return_value=[fake_embedding]
            ):
                dense_results = dense_search(
                    query=query,
                    top_k=10
                )

            self.assertIn(test_id, dense_results["ids"][0])

            print("PASSED: Dense retrieval")

            # STEP 3: BM25 retrieval.
            bm25_results = bm25_search(
                query=query,
                top_k=10
            )

            self.assertTrue(
                any(item["id"] == test_id for item in bm25_results)
            )

            print("PASSED: BM25 retrieval")

            # STEP 4: RRF fusion.
            hybrid_results = reciprocal_rank_fusion(
                dense_results=dense_results,
                bm25_results=bm25_results,
                k=60,
                top_k=10
            )

            self.assertTrue(
                any(item["id"] == test_id for item in hybrid_results)
            )

            print("PASSED: RRF fusion")

            # STEP 5: Cross-Encoder reranking.
            reranked_results = rerank_documents(
                query,
                hybrid_results
            )

            self.assertTrue(
                any(item["id"] == test_id for item in reranked_results)
            )

            print("PASSED: Cross-Encoder reranking")

            print("\n========== HYBRID RETRIEVAL VERIFIED ==========")

        finally:
            collection.delete(
                where={"source_id": source_id}
            )

            print("Temporary test document cleaned up.")


if __name__ == "__main__":
    unittest.main()
