
from unittest.mock import patch

from document_ingestion.document_indexer import (
    chunk_text,
    create_chunk_id,
    index_document_text
)


def test_chunking():

    text = " ".join(f"word{i}" for i in range(1100))

    chunks = chunk_text(
        text,
        chunk_size=500,
        overlap=80
    )

    assert len(chunks) == 3
    assert len(chunks[0].split()) == 500
    assert len(chunks[1].split()) == 500
    assert len(chunks[2].split()) == 260

    print("PASSED: Text chunking and overlap")


def test_invalid_chunk_parameters():

    try:
        chunk_text("sample text", chunk_size=100, overlap=100)
        raise AssertionError("Invalid overlap was accepted.")
    except ValueError:
        pass

    print("PASSED: Invalid chunk parameters rejected")


def test_empty_text():

    try:
        chunk_text("   ")
        raise AssertionError("Empty text was accepted.")
    except ValueError:
        pass

    print("PASSED: Empty document rejected")


def test_deterministic_chunk_id():

    first = create_chunk_id("doc1", 0, "Machine learning")
    second = create_chunk_id("doc1", 0, "Machine learning")

    assert first == second

    print("PASSED: Deterministic chunk IDs")


def test_document_indexing():

    text = " ".join(f"word{i}" for i in range(1100))

    fake_embeddings = [[0.1, 0.2, 0.3]] * 3

    with (
        patch(
            "document_ingestion.document_indexer.generate_embeddings",
            return_value=fake_embeddings
        ) as mock_embed,
        patch(
            "document_ingestion.document_indexer.collection.upsert"
        ) as mock_upsert
    ):

        result = index_document_text(
            text=text,
            source_name="sample.pdf",
            source_id="test-document-001",
            chunk_size=500,
            overlap=80,
            batch_size=16
        )

        assert result["total_chunks"] == 3
        mock_embed.assert_called_once()
        mock_upsert.assert_called_once()

        stored_metadata = mock_upsert.call_args.kwargs["metadatas"]

        assert stored_metadata[0]["title"] == "sample.pdf"
        assert stored_metadata[0]["source_id"] == "test-document-001"

    print("PASSED: Embedding and ChromaDB indexing integration")


def test_invalid_batch_size():

    try:
        index_document_text(
            "sample document",
            "sample.pdf",
            batch_size=0
        )
        raise AssertionError("Invalid batch size was accepted.")
    except ValueError:
        pass

    print("PASSED: Invalid batch size rejected")


if __name__ == "__main__":

    test_chunking()
    test_invalid_chunk_parameters()
    test_empty_text()
    test_deterministic_chunk_id()
    test_document_indexing()
    test_invalid_batch_size()

    print("\nALL DOCUMENT INDEXER TESTS PASSED!")
