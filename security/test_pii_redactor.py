
from security.pii_redactor import redact_pii


text = """
Name: Rahul
Email: rahul@example.com
Phone: +91 9876543210
Aadhaar: 1234 5678 9012

Machine learning uses 3072-dimensional embeddings.
"""

redacted_text = redact_pii(text)

print("========== ORIGINAL TEXT ==========")
print(text)

print("\n========== UNIFIED REDACTION ==========")
print(redacted_text)


# Basic verification
assert "[EMAIL]" in redacted_text
assert "[PHONE]" in redacted_text
assert "[AADHAAR]" in redacted_text
assert "3072-dimensional embeddings" in redacted_text

assert "rahul@example.com" not in redacted_text
assert "+91 9876543210" not in redacted_text
assert "1234 5678 9012" not in redacted_text

print("\nAll PII redaction tests passed!")
