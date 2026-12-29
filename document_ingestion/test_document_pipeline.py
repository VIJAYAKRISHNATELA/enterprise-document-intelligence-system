
import unittest
from unittest.mock import patch, Mock

from document_ingestion.document_pipeline import process_document


class TestDocumentPipeline(unittest.TestCase):

    @patch("document_ingestion.document_pipeline.index_document_text")
    @patch("document_ingestion.document_pipeline.analyze_document")
    @patch("document_ingestion.document_pipeline.upload_document")
    def test_complete_pipeline(
        self, mock_upload, mock_analyze, mock_index
    ):
        mock_upload.return_value = Mock(name="uploaded_file")

        mock_analyze.return_value = "Extracted document content."

        mock_index.return_value = {
            "source_name": "sample.pdf",
            "source_id": "sample.pdf",
            "total_chunks": 2,
            "chunk_ids": ["chunk_1", "chunk_2"]
        }

        result = process_document(
            "sample.pdf",
            "Summarize this document."
        )

        self.assertEqual(result["source_name"], "sample.pdf")
        self.assertEqual(
            result["analysis"],
            "Extracted document content."
        )
        self.assertEqual(
            result["indexing"]["total_chunks"],
            2
        )

        mock_upload.assert_called_once()
        mock_analyze.assert_called_once()
        mock_index.assert_called_once()

        print("PASSED: Complete document pipeline")

    def test_empty_question_rejected(self):
        with self.assertRaises(ValueError):
            process_document("sample.pdf", "")

        print("PASSED: Empty question rejected")

    @patch("document_ingestion.document_pipeline.upload_document")
    def test_upload_failure_stops_pipeline(self, mock_upload):
        mock_upload.side_effect = RuntimeError("Upload failed")

        with self.assertRaises(RuntimeError):
            process_document(
                "sample.pdf",
                "Summarize this document."
            )

        print("PASSED: Upload failure handled")

    @patch("document_ingestion.document_pipeline.index_document_text")
    @patch("document_ingestion.document_pipeline.analyze_document")
    @patch("document_ingestion.document_pipeline.upload_document")
    def test_empty_analysis_rejected(
        self, mock_upload, mock_analyze, mock_index
    ):
        mock_upload.return_value = Mock(name="uploaded_file")
        mock_analyze.return_value = ""

        with self.assertRaises(ValueError):
            process_document(
                "sample.pdf",
                "Summarize this document."
            )

        mock_index.assert_not_called()

        print("PASSED: Empty analysis rejected")


if __name__ == "__main__":
    unittest.main()
