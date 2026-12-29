
from langfuse_config import langfuse

from chroma_retriever import collection
from bm25_index import build_bm25_index
from embedder import generate_embeddings
from reranker import rerank_documents


# ==================================================
# 1. DENSE RETRIEVAL
# ==================================================

def dense_search(query, top_k=10, source_id=None):

    with langfuse.start_as_current_observation(
        as_type="span",
        name="dense-retrieval",
        input={
            "query_length": len(query),
            "top_k": top_k,
            "source_filter_applied": source_id is not None
        }
    ) as span:

        try:
            query_embedding = generate_embeddings(
                [query],
                task_type="RETRIEVAL_QUERY"
            )

            search_config = {
                "query_embeddings": query_embedding,
                "n_results": top_k
            }

            # Restrict retrieval to one uploaded document if requested.
            if source_id is not None:
                search_config["where"] = {
                    "source_id": source_id
                }

            results = collection.query(**search_config)

            result_count = len(results["ids"][0])

            span.update(
                output={
                    "documents_retrieved": result_count,
                    "source_filter_applied": source_id is not None
                }
            )

            return results

        except Exception as error:
            span.update(
                level="ERROR",
                status_message=type(error).__name__
            )
            raise


# ==================================================
# 2. BM25 RETRIEVAL
# ==================================================

def bm25_search(query, top_k=10, source_id=None):

    with langfuse.start_as_current_observation(
        as_type="span",
        name="bm25-retrieval",
        input={
            "query_length": len(query),
            "top_k": top_k,
            "source_filter_applied": source_id is not None
        }
    ) as span:

        try:
            bm25, documents, document_ids, metadatas = (
                build_bm25_index()
            )

            tokenized_query = query.lower().split()

            scores = bm25.get_scores(tokenized_query)

            candidates = zip(
                documents,
                document_ids,
                metadatas,
                scores
            )

            # Restrict candidates to the requested document.
            if source_id is not None:
                candidates = [
                    item for item in candidates
                    if item[2].get("source_id") == source_id
                ]

            ranked_results = sorted(
                candidates,
                key=lambda item: item[3],
                reverse=True
            )

            results = []

            for rank, (document, doc_id, metadata, score) in enumerate(
                ranked_results[:top_k],
                start=1
            ):

                results.append({
                    "id": doc_id,
                    "document": document,
                    "metadata": metadata,
                    "rank": rank,
                    "score": float(score)
                })

            span.update(
                output={
                    "documents_retrieved": len(results),
                    "source_filter_applied": source_id is not None
                }
            )

            return results

        except Exception as error:
            span.update(
                level="ERROR",
                status_message=type(error).__name__
            )
            raise


# ==================================================
# 3. RECIPROCAL RANK FUSION
# ==================================================

def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    k=60,
    top_k=5
):

    with langfuse.start_as_current_observation(
        as_type="span",
        name="rrf-fusion",
        input={
            "dense_results_count": len(dense_results["ids"][0]),
            "bm25_results_count": len(bm25_results),
            "top_k": top_k
        }
    ) as span:

        try:
            fused_results = {}

            # Process dense retrieval results.
            for rank, doc_id in enumerate(
                dense_results["ids"][0],
                start=1
            ):

                fused_results[doc_id] = {
                    "id": doc_id,
                    "document": dense_results["documents"][0][rank - 1],
                    "metadata": dense_results["metadatas"][0][rank - 1],
                    "rrf_score": 1 / (k + rank),
                    "dense_rank": rank,
                    "bm25_rank": None
                }

            # Process BM25 retrieval results.
            for result in bm25_results:

                doc_id = result["id"]
                rank = result["rank"]

                if doc_id not in fused_results:

                    fused_results[doc_id] = {
                        "id": doc_id,
                        "document": result["document"],
                        "metadata": result["metadata"],
                        "rrf_score": 0.0,
                        "dense_rank": None,
                        "bm25_rank": rank
                    }

                else:

                    fused_results[doc_id]["bm25_rank"] = rank

                fused_results[doc_id]["rrf_score"] += (
                    1 / (k + rank)
                )

            # Sort using combined RRF scores.
            ranked_results = sorted(
                fused_results.values(),
                key=lambda item: item["rrf_score"],
                reverse=True
            )

            final_results = ranked_results[:top_k]

            span.update(
                output={
                    "fused_documents": len(fused_results),
                    "final_documents": len(final_results)
                }
            )

            return final_results

        except Exception as error:
            span.update(
                level="ERROR",
                status_message=type(error).__name__
            )
            raise


# ==================================================
# 4. STANDALONE HYBRID RETRIEVAL TEST
# ==================================================

if __name__ == "__main__":

    query = input("\nEnter your search query: ").strip()

    if not query:

        print("Please enter a valid query.")

    else:

        # STEP 1: DENSE RETRIEVAL
        print("\nRunning dense retrieval...")

        dense_results = dense_search(
            query=query,
            top_k=10
        )

        print(
            "Dense documents retrieved:",
            len(dense_results["ids"][0])
        )

        # STEP 2: BM25 RETRIEVAL
        print("\nRunning BM25 retrieval...")

        bm25_results = bm25_search(
            query=query,
            top_k=10
        )

        print(
            "BM25 documents retrieved:",
            len(bm25_results)
        )

        # STEP 3: RRF FUSION
        print("\nRunning RRF fusion...")

        hybrid_results = reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            k=60,
            top_k=5
        )

        print(
            "RRF candidate documents:",
            len(hybrid_results)
        )

        # STEP 4: CROSS-ENCODER RE-RANKING
        print("\nRunning Cross-Encoder re-ranking...")

        reranked_results = rerank_documents(
            query,
            hybrid_results
        )

        print(
            "Re-ranked documents:",
            len(reranked_results)
        )

        # STEP 5: DISPLAY RESULTS
        print(
            "\n========== CROSS-ENCODER RE-RANKED RESULTS =========="
        )

        for rank, result in enumerate(
            reranked_results,
            start=1
        ):

            print(f"\nFinal Rank: {rank}")
            print("Document ID:", result["id"])
            print("Title:", result["metadata"]["title"])

            print(
                "Cross-Encoder Score:",
                round(result["rerank_score"], 4)
            )

            print(
                "Original RRF Score:",
                round(result["rrf_score"], 6)
            )

            print("Dense Rank:", result["dense_rank"])
            print("BM25 Rank:", result["bm25_rank"])
            print("Content:", result["document"][:300])

        print(
            "\n========== HYBRID RETRIEVAL COMPLETED =========="
        )

        langfuse.flush()
