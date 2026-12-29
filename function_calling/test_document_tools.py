
from function_calling.document_tools import search_documents
def test_valid_query():
    results = search_documents(
        query="What is machine learning?",
        top_k=5
    )

    assert isinstance(results, list)
    assert len(results) <= 5

    print("Valid query test passed!")


def test_empty_query():
    try:
        search_documents("", 5)
    except ValueError:
        print("Empty query test passed!")
    else:
        raise AssertionError("Expected ValueError")


def test_invalid_top_k():
    try:
        search_documents("Machine learning", 100)
    except ValueError:
        print("Invalid top_k test passed!")
    else:
        raise AssertionError("Expected ValueError")


def test_invalid_query_type():
    try:
        search_documents(123, 5)
    except ValueError:
        print("Invalid query type test passed!")
    else:
        raise AssertionError("Expected ValueError")


if __name__ == "__main__":
    test_valid_query()
    test_empty_query()
    test_invalid_top_k()
    test_invalid_query_type()

    print("\nAll document tool tests completed!")
