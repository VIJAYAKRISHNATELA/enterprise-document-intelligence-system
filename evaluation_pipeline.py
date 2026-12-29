
from security.pii_redactor import redact_pii

from hybrid_retriever import (
    dense_search,
    bm25_search,
    reciprocal_rank_fusion
)

from reranker import rerank_documents
from answer_generator import generate_answer
from langfuse_config import langfuse


# ==========================================
# 1. RETRIEVE CONTEXTS
# ==========================================

def retrieve_contexts(question):

    dense_results = dense_search(
        query=question,
        top_k=10
    )

    bm25_results = bm25_search(
        query=question,
        top_k=10
    )

    hybrid_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        k=60,
        top_k=5
    )

    reranked_results = rerank_documents(
        query=question,
        documents=hybrid_results
    )

    contexts = [
        result["document"]
        for result in reranked_results
    ]

    return contexts


# ==========================================
# 2. COMPLETE RAG PIPELINE WITH LANGFUSE
# ==========================================

def run_rag_pipeline(question):

    # Redact PII before retrieval, Gemini, and LangFuse.
    safe_question = redact_pii(question)

    try:
        with langfuse.start_as_current_observation(
            as_type="span",
            name="rag-request",
            input={
                "question_length": len(safe_question)
            }
        ) as trace:

            try:
                # Stage 1: Retrieve using redacted question.
                contexts = retrieve_contexts(safe_question)

                # Stage 2: Generate answer using redacted question.
                answer = generate_answer(
                    question=safe_question,
                    contexts=contexts
                )

                # Record metadata only.
                # Do not log the generated answer because it may
                # contain confidential document information.

                trace.update(
                    output={
                        "status": "completed",
                        "number_of_contexts": len(contexts),
                        "answer_content_logged": False
                    }
                )

                return contexts, answer

            except Exception as error:

                trace.update(
                    level="ERROR",
                    status_message=type(error).__name__,
                    output={
                        "status": "failed"
                    }
                )

                raise

    finally:
        langfuse.flush()


# ==========================================
# 3. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    question = (
        "What is machine learning? "
        "My email is vijay@example.com "
        "and my phone is 9876543210."
    )

    contexts, answer = run_rag_pipeline(question)

    print("\n========== RETRIEVED CONTEXTS ==========")

    for index, context in enumerate(contexts, start=1):
        print(f"\nContext {index}:")
        print(context[:300])

    print("\n========== GENERATED ANSWER ==========")
    print(answer)
