
from google.genai import types

from function_calling.gemini_function_handler import (
    sanitize_function_call_content
)


def test_sdk_function_call_pii_sanitization():

    original_email = "john@example.com"
    signature = b"simulated_thought_signature"

    content = types.Content(
        role="model",
        parts=[
            types.Part(
                thought_signature=signature,
                function_call=types.FunctionCall(
                    name="search_documents",
                    args={
                        "query": f"Find {original_email}",
                        "top_k": 1
                    }
                )
            )
        ]
    )

    safe_content = sanitize_function_call_content(content)
    safe_part = safe_content.parts[0]

    # TEST 1: Original content remains unchanged.
    assert content.parts[0].function_call.args["query"] == (
        f"Find {original_email}"
    )

    # TEST 2: PII is redacted in copied content.
    assert "[EMAIL]" in safe_part.function_call.args["query"]
    assert original_email not in safe_part.function_call.args["query"]

    # TEST 3: Thought signature is preserved.
    assert safe_part.thought_signature == signature

    # TEST 4: Sanitized content can be serialized.
    serialized_content = safe_content.model_dump_json()
    assert original_email not in serialized_content

    print("PASSED: Original SDK content remains unchanged.")
    print("PASSED: Function-call arguments are redacted.")
    print("PASSED: Thought signature is preserved.")
    print("PASSED: Sanitized SDK content is serializable.")


if __name__ == "__main__":
    test_sdk_function_call_pii_sanitization()
