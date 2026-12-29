
from rank_bm25 import BM25Okapi

from chroma_retriever import collection


# ==================================================
# 1. BUILD BM25 INDEX
# ==================================================

def build_bm25_index():

    # Retrieve all stored documents from ChromaDB
    data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = data["documents"]
    document_ids = data["ids"]
    metadatas = data["metadatas"]

    print("Total documents retrieved:", len(documents))

    # Tokenize all documents
    tokenized_documents = [
        document.lower().split()
        for document in documents
    ]

    # Build BM25 index
    bm25 = BM25Okapi(tokenized_documents)

    print("BM25 index created successfully!")

    return bm25, documents, document_ids, metadatas


# ==================================================
# 2. BM25 SEARCH
# ==================================================

def search_bm25(
    query,
    bm25,
    documents,
    document_ids,
    metadatas,
    top_k=3
):

    # Tokenize the user query
    tokenized_query = query.lower().split()

    # Calculate relevance scores for all documents
    scores = bm25.get_scores(tokenized_query)

    # Pair documents with their IDs, metadata and scores
    ranked_results = sorted(
        zip(documents, document_ids, metadatas, scores),
        key=lambda item: item[3],
        reverse=True
    )

    print("\n========== BM25 SEARCH RESULTS ==========")

    # Display top-k results
    for rank, (document, doc_id, metadata, score) in enumerate(
        ranked_results[:top_k], start=1
    ):

        print(f"\nRank: {rank}")
        print(f"Document ID: {doc_id}")
        print(f"Title: {metadata['title']}")
        print(f"BM25 Score: {score:.4f}")
        print(f"Content: {document[:300]}")


# ==================================================
# 3. MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    print("\n========== BUILDING BM25 INDEX ==========")

    # Build the index
    bm25, documents, document_ids, metadatas = (
        build_bm25_index()
    )

    # Display index details
    print("\n========== BM25 INDEX DETAILS ==========")
    print("Total indexed documents:", len(documents))

    if not documents:
        raise ValueError("No documents found in ChromaDB.")

    print("First document ID:", document_ids[0])
    print("First document title:", metadatas[0]["title"])

    # Accept user query
    query = input("\nEnter your search query: ").strip()

    if not query:
        print("Please enter a valid search query.")

    else:

        # Perform BM25 search
        search_bm25(
            query=query,
            bm25=bm25,
            documents=documents,
            document_ids=document_ids,
            metadatas=metadatas,
            top_k=3
        )

    print("\n========== BM25 SEARCH COMPLETED ==========")
