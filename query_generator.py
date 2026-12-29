
from config import client


def generate_queries(original_query):

    prompt = f"""
    Generate exactly 3 alternative search queries
    for the following question:

    {original_query}

    Requirements:
    - Preserve the original meaning.
    - Use different wording.
    - Return only the 3 queries.
    - Put each query on a separate line.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    generated_text = response.text

    queries = [
        line.strip().lstrip("0123456789.-) ")
        for line in generated_text.splitlines()
        if line.strip()
    ]

    return queries


if __name__ == "__main__":

    original_query = "How do computers learn from data?"

    queries = generate_queries(original_query)

    print("\n========== ORIGINAL QUERY ==========")
    print(original_query)

    print("\n========== GENERATED QUERIES ==========")

    for index, query in enumerate(queries, start=1):
        print(f"{index}. {query}")
