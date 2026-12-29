
from security.pii_redactor import redact_pii


def test_email_redaction():
    result = redact_pii("Contact john@example.com")

    assert "john@example.com" not in result
    assert "[EMAIL]" in result


def test_phone_redaction():
    result = redact_pii("Phone: 9876543210")

    assert "9876543210" not in result
    assert "[PHONE]" in result


def test_aadhaar_redaction():
    result = redact_pii("Aadhaar: 1234 5678 9012")

    assert "1234 5678 9012" not in result
    assert "[AADHAAR]" in result


def test_multiple_pii_redaction():
    text = (
        "Email: john@example.com, "
        "Phone: 9876543210, "
        "Aadhaar: 1234 5678 9012"
    )

    result = redact_pii(text)

    assert "[EMAIL]" in result
    assert "[PHONE]" in result
    assert "[AADHAAR]" in result


def test_normal_text_preserved():
    text = "Machine learning is a branch of artificial intelligence."

    result = redact_pii(text)

    assert result == text


def test_invalid_input():
    try:
        redact_pii(123)
    except TypeError:
        pass
    else:
        raise AssertionError("Expected TypeError for invalid input")


def run_tests():
    tests = [
        test_email_redaction,
        test_phone_redaction,
        test_aadhaar_redaction,
        test_multiple_pii_redaction,
        test_normal_text_preserved,
        test_invalid_input,
    ]

    passed = 0

    for test in tests:
        test()
        print(f"PASSED: {test.__name__}")
        passed += 1

    print(f"\nResults: {passed}/{len(tests)} tests passed.")


if __name__ == "__main__":
    run_tests()
