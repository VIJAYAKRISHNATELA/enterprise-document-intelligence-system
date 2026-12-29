
from rank_bm25 import BM25Okapi


documents = [
    "Python is widely used in machine learning and artificial intelligence.",
    "Java is a popular programming language used for enterprise applications.",
    "Machine learning allows computers to learn patterns from data."
]


# Step 1: Tokenize documents
tokenized_documents = [
    document.lower().split()
    for document in documents
]


# Step 2: Create BM25 index
bm25 = BM25Okapi(tokenized_documents)


# Step 3: Get user query
query = "Python machine learning"

tokenized_query = query.lower().split()


# Step 4: Calculate BM25 scores
scores = bm25.get_scores(tokenized_query)


# Step 5: Rank documents
ranked_results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)


# Step 6: Display results
print("\n========== BM25 SEARCH RESULTS ==========")

for rank, (document, score) in enumerate(ranked_results, start=1):
    print(f"\nRank: {rank}")
    print(f"Score: {score:.4f}")
    print(f"Document: {document}")
