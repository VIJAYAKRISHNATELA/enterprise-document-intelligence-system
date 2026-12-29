from reranker import rerank_documents
from query_generator import generate_queries
from embedder import generate_embeddings
from chroma_retriever import collection


# Search ChromaDB using one query
def search_single_query(query):

    print("\nSearching for:", query)

    query_embedding = generate_embeddings(
        [query],
        task_type="RETRIEVAL_QUERY"
    )

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5
    )

    return results


# Search ChromaDB using multiple queries
def multi_query_search(original_query):

    alternative_queries = generate_queries(original_query)

    all_queries = [original_query] + alternative_queries

    all_results = []

    for query in all_queries:

        results = search_single_query(query)

        all_results.append(results)

    return all_results

# Combine results and remove duplicate documents
def deduplicate_results(all_results):

    unique_documents = {}

    for results in all_results:

        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        for doc_id, document, metadata in zip(
            ids,
            documents,
            metadatas
        ):

            if doc_id not in unique_documents:

                unique_documents[doc_id] = {
                    "id": doc_id,
                    "document": document,
                    "metadata": metadata
                }

    return list(unique_documents.values())

# Main execution
if __name__ == "__main__":

    original_query = "How do computers learn from data?"

    all_results = multi_query_search(original_query)

    unique_documents = deduplicate_results(all_results)

    print("\n========== MULTI-QUERY SUMMARY ==========")

    print("Total queries searched:", len(all_results))

    total_documents = sum(
        len(result["ids"][0]) for result in all_results
    )

    print("Total retrieved documents:", total_documents)

    print("\n========== DEDUPLICATION SUMMARY ==========")

    print("Unique documents:", len(unique_documents))

    for index, result in enumerate(unique_documents, start=1):

        print(f"\nRank: {index}")
        print("ID:", result["id"])
        print("Title:", result["metadata"].get("title"))

    # Cross-Encoder re-ranking
    reranked_documents = rerank_documents(
        original_query,
        unique_documents
    )

    print("\n========== FINAL RERANKED RESULTS ==========")

    for index, result in enumerate(reranked_documents, start=1):

        print(f"\nRank: {index}")
        print("ID:", result["id"])
        print("Title:", result["metadata"].get("title"))
        print("Cross-Encoder Score:", result["rerank_score"])