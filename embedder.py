
from config import client, EMBEDDING_MODEL
from langfuse_config import langfuse


def generate_embeddings(texts, task_type="RETRIEVAL_DOCUMENT"):

    """
    Generate embeddings and record the operation in LangFuse.
    """

    with langfuse.start_as_current_observation(
        as_type="span",
        name="embedding-generation",
        input={
            "number_of_texts": len(texts),
            "task_type": task_type
        }
    ) as span:

        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config={
                    "task_type": task_type
                }
            )

            embeddings = [
                item.values
                for item in response.embeddings
            ]

            span.update(
                output={
                    "number_of_embeddings": len(embeddings),
                    "dimensions": len(embeddings[0]) if embeddings else 0
                },
                metadata={
                    "embedding_model": EMBEDDING_MODEL
                }
            )

            return embeddings

        except Exception as error:
            span.update(
                level="ERROR",
                status_message=type(error).__name__,
                output={
                    "status": "failed"
                }
            )
            raise


if __name__ == "__main__":

    sample_texts = [
        "Artificial intelligence enables machines to perform intelligent tasks.",
        "Machine learning allows computers to learn from data."
    ]

    print("Generating embeddings...")

    vectors = generate_embeddings(sample_texts)

    print("\nEmbedding generation successful!")
    print("Number of embeddings:", len(vectors))
    print("Dimensions of first embedding:", len(vectors[0]))
    print("\nFirst embedding preview:")
    print(vectors[0][:10])

    langfuse.flush()
