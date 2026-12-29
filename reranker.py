
from sentence_transformers import CrossEncoder
from langfuse_config import langfuse


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

reranker = CrossEncoder(MODEL_NAME)

print("Cross-Encoder model loaded successfully!")


# ==========================================
# CROSS-ENCODER RE-RANKING FUNCTION
# ==========================================

def rerank_documents(query, documents):

    # Create a LangFuse span for reranking.
    # Do not log the actual query or document contents.
    with langfuse.start_as_current_observation(
        as_type="span",
        name="cross-encoder-reranking",
        input={
            "query_length": len(query),
            "number_of_documents": len(documents)
        }
    ) as span:

        try:
            # Create query-document pairs.
            # The Cross-Encoder still receives the actual query
            # and document contents for relevance scoring.
            pairs = [
                [query, result["document"]]
                for result in documents
            ]

            print("Query-document pairs created:", len(pairs))

            # Predict relevance scores.
            scores = reranker.predict(pairs)

            # Attach relevance scores to documents.
            for result, score in zip(documents, scores):
                result["rerank_score"] = float(score)

            # Sort documents by Cross-Encoder score.
            reranked_documents = sorted(
                documents,
                key=lambda result: result["rerank_score"],
                reverse=True
            )

            # Record successful reranking.
            span.update(
                output={
                    "number_of_documents_reranked": len(reranked_documents),
                    "top_score": (
                        reranked_documents[0]["rerank_score"]
                        if reranked_documents else None
                    )
                },
                metadata={
                    "reranker_model": MODEL_NAME
                }
            )

            return reranked_documents

        except Exception as error:
            span.update(
                level="ERROR",
                status_message=type(error).__name__
            )
            raise
