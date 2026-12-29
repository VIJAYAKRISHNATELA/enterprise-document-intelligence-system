
from security.injection_detector import detect_prompt_injection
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
# 1. COMPLETE RAG QUERY PIPELINE
# ==========================================

def answer_question(question, source_id=None):

    # STEP 1: EARLY PROMPT INJECTION DETECTION

    question_check = detect_prompt_injection(question)

    if question_check["is_suspicious"]:

        print("\n========== SECURITY ALERT ==========")
        print("Suspicious question detected!")
        print("Retrieval cancelled for security.")

        return (
            "The request was blocked because it contains "
            "a potentially suspicious instruction."
        )

    # STEP 2: PII REDACTION

    safe_question = redact_pii(question)

    print("\n========== PII PROTECTION ==========")
    print("User question processed for PII protection.")

    # STEP 3: CREATE PARENT LANGFUSE OBSERVATION
    # Log metadata only, not the actual question or filename.

    with langfuse.start_as_current_observation(
        as_type="span",
        name="rag-query-pipeline",
        input={
            "question_length": len(safe_question),
            "source_filter_applied": source_id is not None
        }
    ) as pipeline:

        try:

            # STEP 4: DENSE RETRIEVAL

            print("\n========== DENSE RETRIEVAL ==========")

            dense_results = dense_search(
                safe_question,
                top_k=10,
                source_id=source_id
            )

            # STEP 5: BM25 RETRIEVAL

            print("\n========== BM25 RETRIEVAL ==========")

            bm25_results = bm25_search(
                safe_question,
                top_k=10,
                source_id=source_id
            )

            # STEP 6: RECIPROCAL RANK FUSION

            print("\n========== RECIPROCAL RANK FUSION ==========")

            fused_results = reciprocal_rank_fusion(
                dense_results,
                bm25_results,
                k=60,
                top_k=5
            )

            # STEP 7: CROSS-ENCODER RERANKING

            print("\n========== CROSS-ENCODER RERANKING ==========")

            reranked_results = rerank_documents(
                safe_question,
                fused_results
            )

            # STEP 8: EXTRACT DOCUMENT CONTEXTS

            print("\n========== ANSWER GENERATION ==========")

            contexts = [
                result["document"]
                for result in reranked_results
            ]

            # STEP 9: SECURITY-AWARE ANSWER GENERATION

            answer = generate_answer(
                safe_question,
                contexts
            )

            # STEP 10: UPDATE PARENT OBSERVATION
            # Do not log the generated answer because it may
            # contain confidential document information.

            pipeline.update(
                output={
                    "status": "completed",
                    "number_of_contexts": len(contexts),
                    "answer_content_logged": False
                }
            )

            return answer

        except Exception as error:

            # Record error type without exposing raw error details.

            pipeline.update(
                output={
                    "status": "failed"
                },
                level="ERROR",
                status_message=type(error).__name__
            )

            raise


# ==========================================
# 2. APPLICATION ENTRY POINT
# ==========================================

def main():

    print("=" * 60)
    print("     ENTERPRISE DOCUMENT INTELLIGENCE SYSTEM")
    print("=" * 60)

    try:

        while True:

            question = input(
                "\nEnter your question (or type 'exit'): "
            ).strip()

            # EXIT APPLICATION

            if question.lower() == "exit":

                print("\nExiting application...")
                break

            # EMPTY INPUT VALIDATION

            if not question:

                print("Please enter a valid question.")
                continue

            # PROCESS USER QUESTION
            # No source_id means global retrieval.

            answer = answer_question(question)

            # DISPLAY FINAL ANSWER

            print("\n========== FINAL ANSWER ==========")
            print(answer)

    finally:

        # FLUSH PENDING LANGFUSE OBSERVATIONS

        langfuse.flush()


# ==========================================
# 3. RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    main()
