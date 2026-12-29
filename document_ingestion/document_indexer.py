
import hashlib
from pathlib import Path

from chroma_retriever import collection
from embedder import generate_embeddings


def chunk_text(text, chunk_size=500, overlap=80):
    """Split text into overlapping word-based chunks."""

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Document text cannot be empty.")

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise ValueError("chunk_size must be a positive integer.")

    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or overlap < 0
        or overlap >= chunk_size
    ):
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks


def create_chunk_id(source_id, chunk_index, chunk):
    """Generate a deterministic ID for each document chunk."""

    unique_value = (
        f"{source_id}:{chunk_index}:{chunk}"
    )

    return hashlib.sha256(
        unique_value.encode("utf-8")
    ).hexdigest()


def index_document_text(
    text,
    source_name,
    source_id=None,
    chunk_size=500,
    overlap=80,
    batch_size=16
):
    """Chunk document text, embed it, and store it in ChromaDB."""

    if not isinstance(source_name, str) or not source_name.strip():
        raise ValueError("A valid source name is required.")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer.")

    chunks = chunk_text(
        text,
        chunk_size=chunk_size,
        overlap=overlap
    )

    source_id = source_id or Path(source_name).name

    if not source_id:
        raise ValueError("A valid source ID is required.")

    print("\n========== DOCUMENT INDEXING ==========")
    print("Source:", source_name)
    print("Total chunks:", len(chunks))

    indexed_count = 0

    for start in range(0, len(chunks), batch_size):

        batch_chunks = chunks[start:start + batch_size]

        embeddings = generate_embeddings(
            batch_chunks,
            task_type="RETRIEVAL_DOCUMENT"
        )

        if len(embeddings) != len(batch_chunks):
            raise ValueError(
                "Embedding count does not match chunk count."
            )

        ids = []
        metadatas = []

        for offset, chunk in enumerate(batch_chunks):

            chunk_index = start + offset

            ids.append(
                create_chunk_id(
                    source_id,
                    chunk_index,
                    chunk
                )
            )

            metadatas.append({
                "title": source_name,
                "source": source_name,
                "source_id": source_id,
                "source_type": Path(source_name).suffix.lower().lstrip(".")
                    or "text",
                "chunk_index": chunk_index
            })

        collection.upsert(
            ids=ids,
            documents=batch_chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        indexed_count += len(batch_chunks)

        print(
            f"Indexed {indexed_count}/{len(chunks)} chunks"
        )

    print("Document indexing completed!")

    return {
        "source_name": source_name,
        "source_id": source_id,
        "total_chunks": indexed_count,
        "chunk_ids": [
            create_chunk_id(source_id, i, chunk)
            for i, chunk in enumerate(chunks)
        ]
    }
