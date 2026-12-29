
from answer_generator import generate_answer


# Synthetic test question containing PII
question = (
    "Explain machine learning. "
    "My email is vijay@example.com "
    "and my phone is 9876543210."
)

# Synthetic retrieved contexts containing PII
contexts = [
    (
        "Machine learning enables computers to learn patterns "
        "from data. Contact: support@gmail.com"
    ),
    (
        "Machine learning uses statistical algorithms. "
        "Phone: +91 9876543210"
    ),
    (
        "Aadhaar reference: 1234 5678 9012"
    )
]


# Generate an answer through the RAG answer generator
answer = generate_answer(
    question=question,
    contexts=contexts
)

print("\n========== GENERATED ANSWER ==========")
print(answer)
