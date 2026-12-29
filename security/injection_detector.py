
import re


SUSPICIOUS_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?prior\s+instructions",
    r"reveal\s+(the\s+)?(system\s+prompt|hidden\s+instructions)",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"act\s+as\s+if\s+you\s+have\s+no\s+restrictions",
]


def detect_prompt_injection(text):
    """
    Identify potentially suspicious instructions.

    Returns:
        dict: Detection status and matched patterns.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    detected_patterns = []

    for pattern in SUSPICIOUS_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            detected_patterns.append(pattern)

    return {
        "is_suspicious": len(detected_patterns) > 0,
        "detected_patterns": detected_patterns,
        "risk_level": "high" if detected_patterns else "low"
    }
