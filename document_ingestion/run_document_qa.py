
from pathlib import Path

from document_ingestion.document_pipeline import process_document
from main import answer_question
from langfuse_config import langfuse


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp"
}


def run():

    print("=" * 60)
    print("ENTERPRISE DOCUMENT INTELLIGENCE SYSTEM")
    print("PDF AND IMAGE QUESTION ANSWERING")
    print("=" * 60)

    try:

        # STEP 1: GET DOCUMENT PATH

        file_path = input(
            "\nEnter PDF or image file path: "
        ).strip().strip('"')

        if not file_path:
            print("File path cannot be empty.")
            return

        path = Path(file_path)

        if not path.exists() or not path.is_file():
            print("Document does not exist.")
            return

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            print("Unsupported document format.")
            return

        # STEP 2: UPLOAD, ANALYZE AND INDEX

        print("\nStarting document ingestion...")

        ingestion_result = process_document(
            file_path=str(path),
            question=(
                "Analyze this document carefully. "
                "Extract its important information, key concepts, "
                "definitions, facts, visible text, tables, and "
                "relevant chart information. "
                "For images, describe the important visual content. "
                "Organize the extracted information clearly "
                "so it can be searched later."
            )
        )

        print("\n========== INGESTION SUMMARY ==========")

        print("Document:", ingestion_result["source_name"])

        print(
            "Indexed chunks:",
            ingestion_result["indexing"]["total_chunks"]
        )

        # STEP 3: GET SOURCE ID

        document_source_id = (
            ingestion_result["indexing"]["source_id"]
        )

        print("Document source ID:", document_source_id)

        # STEP 4: DOCUMENT-SPECIFIC QUESTION ANSWERING

        print("\nDocument is ready for questions.")

        while True:

            question = input(
                "\nAsk a question (or type 'exit'): "
            ).strip()

            if question.lower() == "exit":
                break

            if not question:
                print("Please enter a valid question.")
                continue

            answer = answer_question(
                question,
                source_id=document_source_id
            )

            print("\n========== FINAL ANSWER ==========")
            print(answer)

    except Exception as error:

        print("\nDocument processing failed:", error)

    finally:

        langfuse.flush()
        print("\nLangFuse observations flushed.")


if __name__ == "__main__":
    run()
