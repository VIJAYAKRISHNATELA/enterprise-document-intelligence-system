
from hybrid_retriever import (
    dense_search,
    bm25_search,
    reciprocal_rank_fusion
)

from reranker import rerank_documents


def search_documents(
    query: str,
    top_k: int = 5,
    source_id: str = None
):
    """
    Search indexed documents using Hybrid RAG.

    Args:
        query: User's search question.
        top_k: Maximum number of results.
        source_id: Optional application-controlled document filter.

    Returns:
        Relevant document results.
    """

    # STEP 1: VALIDATE QUERY

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    # STEP 2: VALIDATE TOP_K

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or not 1 <= top_k <= 10
    ):
        raise ValueError(
            "top_k must be an integer between 1 and 10."
        )

    # STEP 3: VALIDATE SOURCE ID

    if source_id is not None:

        if (
            not isinstance(source_id, str)
            or not source_id.strip()
        ):
            raise ValueError("Invalid source_id.")

    # STEP 4: DENSE RETRIEVAL

    dense_results = dense_search(
        query,
        top_k=10,
        source_id=source_id
    )

    # STEP 5: BM25 RETRIEVAL

    bm25_results = bm25_search(
        query,
        top_k=10,
        source_id=source_id
    )

    # STEP 6: RECIPROCAL RANK FUSION

    fused_results = reciprocal_rank_fusion(
        dense_results,
        bm25_results,
        k=60,
        top_k=top_k
    )

    # STEP 7: CROSS-ENCODER RERANKING

    reranked_results = rerank_documents(
        query,
        fused_results
    )

    # STEP 8: RETURN RESULTS

    return reranked_results[:top_k]
