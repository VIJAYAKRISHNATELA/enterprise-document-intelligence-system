
from unittest.mock import patch, MagicMock
from types import SimpleNamespace

from function_calling import gemini_function_handler as handler


def test_pii_is_not_sent_to_gemini():

    original_email = "john@example.com"

    # Simulate Gemini's function call.
    mock_function_call = SimpleNamespace(
        name="search_documents",
        args={
            "query": f"Find {original_email}",
            "top_k": 1
        }
    )

    mock_part = SimpleNamespace(
        function_call=mock_function_call
    )

    mock_content = SimpleNamespace(
        parts=[mock_part]
    )

    mock_candidate = SimpleNamespace(
        content=mock_content
    )

    mock_first_response = SimpleNamespace(
        candidates=[mock_candidate],
        text=None
    )

    # Simulate retrieved documents.
    fake_documents = [
        {
            "id": "test_001",
            "document": f"Contact {original_email} for information.",
            "metadata": {"title": "Test document"},
            "rrf_score": 0.01
        }
    ]

    # Simulate Gemini's final response.
    mock_final_response = MagicMock()
    mock_final_response.text = (
        "The document contains a contact email."
    )

    # Capture both Gemini requests.
    with patch.object(
        handler.client.models,
        "generate_content",
        side_effect=[
            mock_first_response,
            mock_final_response
        ]
    ) as mock_gemini:

        # IMPORTANT: Patch the function registry.
        with patch.dict(
            handler.available_functions,
            {"search_documents": MagicMock(return_value=fake_documents)}
        ):

            mock_search = handler.available_functions[
                "search_documents"
            ]

            result = handler.run_document_search(
                f"Find information about {original_email}"
            )

            # TEST 1: First Gemini request.
            first_contents = str(
                mock_gemini.call_args_list[0].kwargs["contents"]
            )

            assert original_email not in first_contents
            assert "[EMAIL]" in first_contents

            # TEST 2: Function retrieval query.
            retrieval_query = mock_search.call_args.kwargs["query"]

            assert original_email not in retrieval_query
            assert "[EMAIL]" in retrieval_query

            # TEST 3: Second Gemini request.
            second_contents = str(
                mock_gemini.call_args_list[1].kwargs["contents"]
            )

            assert original_email not in second_contents

            # TEST 4: Final answer.
            assert original_email not in result

    print("\nAll PII integration security checks passed!")
    print("PASSED: First Gemini request is redacted.")
    print("PASSED: Retrieval query is redacted.")
    print("PASSED: Second Gemini request contains no original email.")
    print("PASSED: Final answer contains no original email.")


if __name__ == "__main__":
    test_pii_is_not_sent_to_gemini()
