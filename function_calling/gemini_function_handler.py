
from copy import deepcopy
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from function_calling.document_tools import search_documents
from security.injection_detector import detect_prompt_injection
from security.pii_redactor import redact_pii


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)

print("Gemini function handler initialized successfully!")


# ==========================================
# 2. FUNCTION DECLARATION
# ==========================================

search_documents_declaration = types.FunctionDeclaration(
    name="search_documents",
    description=(
        "Search enterprise documents using hybrid retrieval "
        "and return relevant document content."
    ),
    parameters={
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": "The user's document search question."
            },
            "top_k": {
                "type": "INTEGER",
                "description": "Maximum number of documents to retrieve."
            }
        },
        "required": ["query"]
    }
)


# ==========================================
# 3. CREATE GEMINI TOOL
# ==========================================

document_search_tool = types.Tool(
    function_declarations=[
        search_documents_declaration
    ]
)


# ==========================================
# 4. FUNCTION REGISTRY
# ==========================================

available_functions = {
    "search_documents": search_documents
}


# ==========================================
# 5. HANDLE FUNCTION CALL
# ==========================================

def handle_function_call(function_call, source_id=None):

    function_name = function_call.name

    print(f"\nRequested function: {function_name}")

    # STEP 1: AUTHORIZE FUNCTION

    function_to_call = available_functions.get(function_name)

    if function_to_call is None:
        raise ValueError("Unknown function requested.")

    # STEP 2: EXTRACT ARGUMENTS

    arguments = dict(function_call.args or {})

    # STEP 3: VALIDATE ARGUMENT NAMES

    allowed_arguments = {"query", "top_k"}

    if not set(arguments).issubset(allowed_arguments):
        raise ValueError("Unexpected function arguments.")

    # STEP 4: VALIDATE QUERY

    query = arguments.get("query")

    if not isinstance(query, str) or not query.strip():
        raise ValueError(
            "Function query must be a non-empty string."
        )

    # STEP 5: VALIDATE TOP_K

    top_k = arguments.get("top_k", 5)

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= 10
    ):
        raise ValueError(
            "top_k must be an integer between 1 and 10."
        )

    # STEP 6: PII REDACTION

    safe_query = redact_pii(query)

    arguments["query"] = safe_query
    arguments["top_k"] = top_k

    print("Function arguments validated.")
    print("PII redaction applied to function query.")

    # STEP 7: EXECUTE APPROVED FUNCTION

    try:

        if source_id is None:
            result = function_to_call(**arguments)

        else:
            result = function_to_call(
                **arguments,
                source_id=source_id
            )

        # STEP 8: REDACT PII FROM RETRIEVED DOCUMENTS

        safe_results = []

        for document in result:

            safe_document = document.copy()

            if isinstance(safe_document.get("document"), str):

                safe_document["document"] = redact_pii(
                    safe_document["document"]
                )

            safe_results.append(safe_document)

        print("Retrieved document PII redaction completed.")
        print("Function execution completed successfully!")

        return {
            "result": safe_results
        }

    except (ValueError, TypeError) as error:

        print(f"Function execution error: {error}")

        return {
            "error": str(error)
        }


# ==========================================
# 6. SANITIZE GEMINI FUNCTION-CALL CONTENT
# ==========================================

def sanitize_function_call_content(content):

    safe_content = deepcopy(content)

    for part in getattr(safe_content, "parts", None) or []:

        # STEP 1: REDACT PII FROM FUNCTION-CALL ARGUMENTS

        function_call = getattr(part, "function_call", None)

        if function_call:

            arguments = dict(
                getattr(function_call, "args", None) or {}
            )

            if isinstance(arguments.get("query"), str):

                arguments["query"] = redact_pii(
                    arguments["query"]
                )

            function_call.args = arguments

        # STEP 2: REDACT PII FROM TEXT PARTS

        text_content = getattr(part, "text", None)

        if isinstance(text_content, str) and text_content:

            part.text = redact_pii(text_content)

    return safe_content


# ==========================================
# 7. RUN GEMINI FUNCTION CALLING
# ==========================================

def run_document_search(user_question: str, source_id=None):

    # STEP 1: VALIDATE USER QUESTION

    if not isinstance(user_question, str) or not user_question.strip():

        raise ValueError(
            "Question must be a non-empty string."
        )

    if source_id is not None:

        if not isinstance(source_id, str) or not source_id.strip():

            raise ValueError("Invalid source_id.")

    # STEP 2: CHECK PROMPT INJECTION

    injection_check = detect_prompt_injection(user_question)

    if injection_check["is_suspicious"]:

        raise ValueError(
            "Potential prompt injection detected."
        )

    print("\nPrompt injection validation passed.")

    # STEP 3: REDACT PII

    safe_question = redact_pii(user_question)

    print("PII redaction applied.")

    # STEP 4: ASK GEMINI TO SELECT THE SEARCH FUNCTION

    print("\nSending question to Gemini...")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=safe_question,
        config=types.GenerateContentConfig(
            tools=[document_search_tool],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",
                    allowed_function_names=["search_documents"]
                )
            )
        )
    )

    # STEP 5: EXTRACT FUNCTION CALLS

    if not response.candidates:

        raise RuntimeError(
            "Gemini returned no candidates."
        )

    candidate = response.candidates[0]

    candidate_content = candidate.content

    if candidate_content is None:

        raise RuntimeError(
            "Gemini returned empty candidate content."
        )

    function_calls = [
        part.function_call
        for part in (candidate_content.parts or [])
        if getattr(part, "function_call", None) is not None
    ]

    if not function_calls:

        answer = response.text

        if answer:
            return redact_pii(answer)

        raise RuntimeError(
            "Gemini did not return a function call or text."
        )

    print(
        f"Gemini requested {len(function_calls)} function call(s)."
    )

    # STEP 6: EXECUTE AUTHORIZED FUNCTIONS

    function_responses = []

    for function_call in function_calls:

        result = handle_function_call(
            function_call,
            source_id=source_id
        )

        function_responses.append(
            types.Part.from_function_response(
                name=function_call.name,
                response=result
            )
        )

    # STEP 7: SANITIZE FUNCTION-CALL HISTORY

    safe_candidate_content = sanitize_function_call_content(
        candidate_content
    )

    # STEP 8: SEND FUNCTION RESULTS BACK TO GEMINI

    print("\nSending retrieved documents back to Gemini...")

    final_response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(text=safe_question)
                ]
            ),
            safe_candidate_content,
            types.Content(
                role="user",
                parts=function_responses
            )
        ],
        config=types.GenerateContentConfig(
            tools=[document_search_tool]
        )
    )

    # STEP 9: VALIDATE FINAL RESPONSE

    if not final_response.candidates:

        raise RuntimeError(
            "Gemini returned no final response candidates."
        )

    final_answer = final_response.text

    if not final_answer:

        raise RuntimeError(
            "Gemini returned an empty final answer."
        )

    # STEP 10: REDACT OUTPUT PII

    safe_answer = redact_pii(final_answer)

    print("\nGemini function-calling cycle completed successfully!")

    return safe_answer
