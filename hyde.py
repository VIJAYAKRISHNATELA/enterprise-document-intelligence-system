
from config import client
from embedder import generate_embeddings
from chroma_retriever import collection


# ==========================================
# FUNCTION 1: GENERATE HYPOTHETICAL DOCUMENT
# ==========================================

def generate_hypothetical_document(query):

    prompt = f"""
    Write a short, informative document that answers
    the following question.

    Question: {query}

    Write the document in a factual and explanatory style.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    hypothetical_document = response.text

    return hypothetical_document


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    query = "How do computers learn from data?"

    print("\n========== ORIGINAL QUERY ==========")
    print(query)


    # ==========================================
    # STEP 1: NORMAL DENSE RETRIEVAL
    # ==========================================

    print("\nGenerating original query embedding...")

    query_embedding = generate_embeddings(
        [query],
        task_type="RETRIEVAL_QUERY"
    )

    normal_results = collection.query(
        query_embeddings=query_embedding,
        n_results=5
    )

    print("\n========== NORMAL DENSE RETRIEVAL RESULTS ==========")

    for i in range(len(normal_results["ids"][0])):

        document_id = normal_results["ids"][0][i]
        metadata = normal_results["metadatas"][0][i]
        distance = normal_results["distances"][0][i]

        print(f"\nRank: {i + 1}")
        print("Document ID:", document_id)
        print("Title:", metadata.get("title", "Unknown"))
        print("Distance:", round(distance, 4))

        print("-" * 60)


    # ==========================================
    # STEP 2: GENERATE HYPOTHETICAL DOCUMENT
    # ==========================================

    print("\nGenerating hypothetical document...")

    hypothetical_document = generate_hypothetical_document(
        query
    )

    print("\n========== HYPOTHETICAL DOCUMENT ==========")
    print(hypothetical_document)


    # ==========================================
    # STEP 3: GENERATE HYDE EMBEDDING
    # ==========================================

    print("\nGenerating hypothetical document embedding...")

    hypothetical_embedding = generate_embeddings(
        [hypothetical_document],
        task_type="RETRIEVAL_QUERY"
    )

    print("\n========== EMBEDDING INFORMATION ==========")

    print("Number of embeddings:", len(hypothetical_embedding))

    print("Embedding dimensions:", len(hypothetical_embedding[0]))


    # ==========================================
    # STEP 4: HYDE RETRIEVAL
    # ==========================================

    print("\nSearching ChromaDB using HYDE...")

    hyde_results = collection.query(
        query_embeddings=hypothetical_embedding,
        n_results=5
    )

    print("\n========== HYDE SEARCH RESULTS ==========")

    for i in range(len(hyde_results["ids"][0])):

        document_id = hyde_results["ids"][0][i]
        document = hyde_results["documents"][0][i]
        metadata = hyde_results["metadatas"][0][i]
        distance = hyde_results["distances"][0][i]

        print(f"\nRank: {i + 1}")
        print("Document ID:", document_id)
        print("Title:", metadata.get("title", "Unknown"))
        print("Distance:", round(distance, 4))
        print("Content:", document[:300])

        print("-" * 60)


    # ==========================================
    # STEP 5: COMPARE NORMAL AND HYDE RESULTS
    # ==========================================

    normal_ids = set(normal_results["ids"][0])
    hyde_ids = set(hyde_results["ids"][0])

    common_documents = normal_ids.intersection(hyde_ids)

    only_normal = normal_ids - hyde_ids

    only_hyde = hyde_ids - normal_ids

    print("\n========== RETRIEVAL COMPARISON ==========")

    print("\nCommon documents:")

    for document_id in common_documents:
        print(document_id)

    print("\nOnly in normal retrieval:")

    for document_id in only_normal:
        print(document_id)

    print("\nOnly in HYDE retrieval:")

    for document_id in only_hyde:
        print(document_id)

    print("\n========== HYDE PRACTICAL COMPLETED ==========")
