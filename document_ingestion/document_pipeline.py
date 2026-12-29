
from pathlib import Path

from document_ingestion.file_api_service import upload_document
from document_ingestion.multimodal_analyzer import analyze_document
from document_ingestion.document_indexer import index_document_text


def process_document(file_path, question, source_id=None):
    """
    Upload, analyze, and index a document.

    Returns document analysis and indexing information.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty.")

    path = Path(file_path)

    # STEP 1: Upload document to Gemini File API
    print("\n========== DOCUMENT UPLOAD ==========")

    uploaded_file = upload_document(str(path))

    print("Document uploaded successfully!")

    # STEP 2: Analyze document
    print("\n========== DOCUMENT ANALYSIS ==========")

    analysis = analyze_document(
        uploaded_file,
        question
    )

    if not isinstance(analysis, str) or not analysis.strip():
        raise ValueError("Document analysis returned empty content.")

    print("Document analysis completed!")

    # STEP 3: Index analyzed content
    print("\n========== DOCUMENT INDEXING ==========")

    indexing_result = index_document_text(
        text=analysis,
        source_name=path.name,
        source_id=source_id
    )

    print("Document processing completed!")

    return {
        "source_name": path.name,
        "analysis": analysis,
        "indexing": indexing_result
    }
