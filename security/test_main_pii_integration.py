
from unittest.mock import patch

from main import answer_question


def test_main_redacts_pii_before_retrieval():

    original_question = (
        "What is machine learning? "
        "Email: test@example.com "
        "Phone: +91 9876543210 "
        "Aadhaar: 1234 5678 9012"
    )

    safe_question = (
        "What is machine learning? "
        "Email: [EMAIL] "
        "Phone: [PHONE] "
        "Aadhaar: [AADHAAR]"
    )

    fake_dense_results = {
        "ids": [["doc1"]],
        "documents": [["Machine learning uses data."]],
        "metadatas": [[{"title": "Machine Learning"}]]
    }

    fake_bm25_results = [
        {
            "id": "doc1",
            "document": "Machine learning uses data.",
            "metadata": {"title": "Machine Learning"},
            "rank": 1,
            "score": 1.0
        }
    ]

    fake_fused_results = [
        {
            "id": "doc1",
            "document": "Machine learning uses data.",
            "metadata": {"title": "Machine Learning"},
            "rrf_score": 0.03
        }
    ]

    with (
        patch("main.dense_search", return_value=fake_dense_results) as dense,
        patch("main.bm25_search", return_value=fake_bm25_results) as bm25,
        patch("main.reciprocal_rank_fusion", return_value=fake_fused_results),
        patch("main.rerank_documents", return_value=fake_fused_results) as rerank,
        patch("main.generate_answer", return_value="Machine learning learns from data.") as generate
    ):

        answer = answer_question(original_question)

        assert dense.call_args.args[0] == safe_question
        assert bm25.call_args.args[0] == safe_question
        assert rerank.call_args.args[0] == safe_question
        assert generate.call_args.args[0] == safe_question

        assert "test@example.com" not in str(dense.call_args)
        assert "9876543210" not in str(bm25.call_args)
        assert "1234 5678 9012" not in str(rerank.call_args)

        assert answer == "Machine learning learns from data."

    print("\nPASSED: Dense retrieval received redacted query.")
    print("PASSED: BM25 received redacted query.")
    print("PASSED: Reranking received redacted query.")
    print("PASSED: Answer generation received redacted query.")
    print("PASSED: Original PII was not passed downstream.")
    print("\nALL MAIN PII INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    test_main_redacts_pii_before_retrieval()
