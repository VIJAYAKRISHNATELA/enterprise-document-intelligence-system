
from types import SimpleNamespace
from unittest.mock import patch

from answer_generator import generate_answer
from langfuse_config import langfuse


def test_generated_answer_pii_redaction():

    # 1. Simulate Gemini generating sensitive information

    generated_answer = """
    Contact support@example.com.
    Phone: +91 9876543210
    Aadhaar: 1234 5678 9012

    Machine learning uses embeddings.
    """

    mock_response = SimpleNamespace(
        text=generated_answer,
        prompt_feedback=None,
        candidates=[],
        usage_metadata=SimpleNamespace(
            prompt_token_count=20,
            candidates_token_count=30,
            total_token_count=50
        )
    )

    # 2. Mock the Gemini API call

    with patch(
        "answer_generator.client.models.generate_content",
        return_value=mock_response
    ) as mock_generate:

        # 3. Execute actual application function

        answer = generate_answer(
            question="Explain machine learning.",
            contexts=[
                "Machine learning enables computers "
                "to learn patterns from data."
            ]
        )

        # 4. Verify Gemini was called

        mock_generate.assert_called_once()

        # 5. Verify email redaction

        assert "[EMAIL]" in answer
        assert "support@example.com" not in answer

        # 6. Verify phone redaction

        assert "[PHONE]" in answer
        assert "+91 9876543210" not in answer

        # 7. Verify Aadhaar redaction

        assert "[AADHAAR]" in answer
        assert "1234 5678 9012" not in answer

        # 8. Verify normal information is preserved

        assert "Machine learning uses embeddings." in answer

        # 9. Display results

        print("\nPASSED: Generated email was redacted.")
        print("PASSED: Generated phone number was redacted.")
        print("PASSED: Generated Aadhaar was redacted.")
        print("PASSED: Normal information was preserved.")

        print("\n========== SAFE GENERATED ANSWER ==========")
        print(answer)


if __name__ == "__main__":

    try:

        test_generated_answer_pii_redaction()

        print("\n====================================")
        print("ALL OUTPUT PII TESTS PASSED")
        print("====================================")

    finally:

        langfuse.flush()
