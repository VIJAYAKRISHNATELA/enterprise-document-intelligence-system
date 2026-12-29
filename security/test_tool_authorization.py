from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from function_calling.gemini_function_handler import (
    handle_function_call
)


# ==========================================
# TEST 1: Unknown function rejection
# ==========================================

def test_unknown_function_rejected():

    fake_function_call = SimpleNamespace(
        name="delete_all_documents",
        args={}
    )

    try:
        handle_function_call(fake_function_call)

        assert False, "Unknown function was not rejected."

    except ValueError as error:
        assert str(error) == "Unknown function requested."

    print("PASSED: Unknown function was rejected.")


# ==========================================
# TEST 2: Unexpected argument rejection
# ==========================================

def test_unexpected_argument_rejected():

    fake_function_call = SimpleNamespace(
        name="search_documents",
        args={
            "query": "Explain machine learning",
            "top_k": 3,
            "delete_all": True
        }
    )

    mock_search = MagicMock()

    with patch.dict(
        "function_calling.gemini_function_handler.available_functions",
        {"search_documents": mock_search}
    ):

        try:
            handle_function_call(fake_function_call)

            assert False, "Unexpected argument was not rejected."

        except ValueError as error:
            assert str(error) == "Unexpected function arguments."

        mock_search.assert_not_called()

    print("PASSED: Unexpected argument was rejected.")
    print("PASSED: Search function was not executed.")


# ==========================================
# TEST 3: Missing query rejection
# ==========================================

def test_missing_query_rejected():

    fake_function_call = SimpleNamespace(
        name="search_documents",
        args={
            "top_k": 3
        }
    )

    mock_search = MagicMock()

    with patch.dict(
        "function_calling.gemini_function_handler.available_functions",
        {"search_documents": mock_search}
    ):

        try:
            handle_function_call(fake_function_call)

            assert False, "Missing query was not rejected."

        except ValueError as error:
            assert str(error) == (
                "Function query must be a non-empty string."
            )

        mock_search.assert_not_called()

    print("PASSED: Missing query was rejected.")
    print("PASSED: Search function was not executed.")


# ==========================================
# TEST 4: Empty query rejection
# ==========================================

def test_empty_query_rejected():

    fake_function_call = SimpleNamespace(
        name="search_documents",
        args={
            "query": "   ",
            "top_k": 3
        }
    )

    mock_search = MagicMock()

    with patch.dict(
        "function_calling.gemini_function_handler.available_functions",
        {"search_documents": mock_search}
    ):

        try:
            handle_function_call(fake_function_call)

            assert False, "Empty query was not rejected."

        except ValueError as error:
            assert str(error) == (
                "Function query must be a non-empty string."
            )

        mock_search.assert_not_called()

    print("PASSED: Empty query was rejected.")
    print("PASSED: Search function was not executed.")


# ==========================================
# TEST 5: Invalid top_k rejection
# ==========================================

def test_invalid_top_k_rejected():

    invalid_values = [
        0,
        -5,
        11,
        True,
        False,
        "5",
        2.5,
        None
    ]

    mock_search = MagicMock(return_value=[])

    with patch.dict(
        "function_calling.gemini_function_handler.available_functions",
        {"search_documents": mock_search}
    ):

        for value in invalid_values:

            fake_function_call = SimpleNamespace(
                name="search_documents",
                args={
                    "query": "Explain machine learning",
                    "top_k": value
                }
            )

            try:
                handle_function_call(fake_function_call)

                assert False, (
                    f"Invalid top_k value {value!r} was not rejected."
                )

            except ValueError as error:
                assert str(error) == (
                    "top_k must be an integer between 1 and 10."
                )

            mock_search.assert_not_called()

            print(
                f"PASSED: Invalid top_k value {value!r} was rejected."
            )

    print(
        "PASSED: Search function was not executed for invalid top_k."
    )


# ==========================================
# TEST 6: Valid top_k acceptance
# ==========================================

def test_valid_top_k_accepted():

    fake_function_call = SimpleNamespace(
        name="search_documents",
        args={
            "query": "Explain machine learning",
            "top_k": 5
        }
    )

    mock_search = MagicMock(return_value=[])

    with patch.dict(
        "function_calling.gemini_function_handler.available_functions",
        {"search_documents": mock_search}
    ):

        handle_function_call(fake_function_call)

        mock_search.assert_called_once_with(
            query="Explain machine learning",
            top_k=5
        )

    print("PASSED: Valid top_k value 5 was accepted.")
    print("PASSED: Search function executed with correct arguments.")


# ==========================================
# TEST 7: Default top_k acceptance
# ==========================================

def test_default_top_k_accepted():

    fake_function_call = SimpleNamespace(
        name="search_documents",
        args={
            "query": "Explain machine learning"
        }
    )

    received_top_k = []

    def mock_search(query, top_k=5):

        received_top_k.append(top_k)

        return []

    with patch.dict(
        "function_calling.gemini_function_handler.available_functions",
        {"search_documents": mock_search}
    ):

        handle_function_call(fake_function_call)

    assert received_top_k == [5]

    print("PASSED: Omitted top_k used the default value 5.")


# ==========================================
# TEST 8: Valid top_k boundary values
# ==========================================

def test_valid_top_k_boundaries():

    mock_search = MagicMock(return_value=[])

    with patch.dict(
        "function_calling.gemini_function_handler.available_functions",
        {"search_documents": mock_search}
    ):

        for value in [1, 10]:

            fake_function_call = SimpleNamespace(
                name="search_documents",
                args={
                    "query": "Explain machine learning",
                    "top_k": value
                }
            )

            handle_function_call(fake_function_call)

            mock_search.assert_called_with(
                query="Explain machine learning",
                top_k=value
            )

    assert mock_search.call_count == 2

    print("PASSED: Minimum valid top_k value 1.")
    print("PASSED: Maximum valid top_k value 10.")


# ==========================================
# RUN ALL TESTS
# ==========================================

if __name__ == "__main__":

    test_unknown_function_rejected()
    test_unexpected_argument_rejected()
    test_missing_query_rejected()
    test_empty_query_rejected()
    test_invalid_top_k_rejected()
    test_valid_top_k_accepted()
    test_default_top_k_accepted()
    test_valid_top_k_boundaries()