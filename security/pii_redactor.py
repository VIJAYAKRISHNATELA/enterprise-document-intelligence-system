import re


def redact_emails(text):
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    pattern = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"

    return re.sub(pattern, "[EMAIL]", text)


def redact_phone_numbers(text):
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    pattern = r"(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)"

    return re.sub(pattern, "[PHONE]", text)


def redact_aadhaar(text):
    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    pattern = r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)"

    return re.sub(pattern, "[AADHAAR]", text)



def redact_pii(text):
    """
    Redact common PII from text.

    Supported:
        - Email addresses
        - Indian mobile number formats
        - Aadhaar-like 12-digit numbers
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = redact_emails(text)
    text = redact_phone_numbers(text)
    text = redact_aadhaar(text)

    return text