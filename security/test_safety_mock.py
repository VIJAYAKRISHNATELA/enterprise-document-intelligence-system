
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from answer_generator import generate_answer
from langfuse_config import langfuse


def test_response_safety_block():

    # 1. Create a simulated Gemini safety response
    mock_response = SimpleNamespace(
        prompt_feedback=None,
        candidates=[
            SimpleNamespace(
                finish_reason=types.FinishReason.SAFETY
            )
        ]
    )

    # 2. Replace the real Gemini API call with our mock
    with patch(
        "answer_generator.client.models.generate_content",
        return_value=mock_response
    ) as mock_generate:

        # 3. Call our actual answer-generation function
        answer = generate_answer(
            question="Explain machine learning.",
            contexts=[
                "Machine learning enables computers "
                "to learn patterns from data."
            ]
        )

        # 4. Verify the safety message
        expected_message = (
            "The response was blocked by Gemini safety filters. "
            "Please try a different question."
        )

        assert answer == expected_message

        # 5. Verify that the mocked API was called
        mock_generate.assert_called_once()

        print("\nSafety mock test passed!")
        print("Returned message:", answer)


if __name__ == "__main__":

    try:
        test_response_safety_block()

    finally:
        langfuse.flush()
