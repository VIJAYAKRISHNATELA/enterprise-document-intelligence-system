
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from answer_generator import generate_answer
from langfuse_config import langfuse


def test_prompt_safety_block():

    # 1. Create a simulated prompt-block response
    mock_response = SimpleNamespace(
        prompt_feedback=SimpleNamespace(
            block_reason=types.BlockedReason.SAFETY
        ),
        candidates=[]
    )

    # 2. Replace the real Gemini API call
    with patch(
        "answer_generator.client.models.generate_content",
        return_value=mock_response
    ) as mock_generate:

        # 3. Execute our actual application function
        answer = generate_answer(
            question="Explain machine learning.",
            contexts=[
                "Machine learning enables computers "
                "to learn patterns from data."
            ]
        )

        # 4. Verify the expected fallback message
        expected_message = (
            "The request was blocked by Gemini safety filters. "
            "Please rephrase your question."
        )

        assert answer == expected_message

        # 5. Verify the mocked API was called
        mock_generate.assert_called_once()

        print("\nPrompt-level safety mock test passed!")
        print("Returned message:", answer)


if __name__ == "__main__":

    try:
        test_prompt_safety_block()

    finally:
        langfuse.flush()
