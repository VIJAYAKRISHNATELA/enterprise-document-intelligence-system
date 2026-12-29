
import tempfile
from pathlib import Path
from unittest.mock import patch, Mock

from document_ingestion.file_api_service import (
    validate_document,
    upload_document,
)


def test_valid_pdf():

    with tempfile.NamedTemporaryFile(suffix=".pdf") as file:
        file.write(b"sample pdf content")
        file.flush()

        result = validate_document(file.name)

        assert result.suffix == ".pdf"

    print("PASSED: PDF validation")


def test_valid_image():

    with tempfile.NamedTemporaryFile(suffix=".png") as file:
        file.write(b"sample image content")
        file.flush()

        result = validate_document(file.name)

        assert result.suffix == ".png"

    print("PASSED: Image validation")


def test_unsupported_file():

    with tempfile.NamedTemporaryFile(suffix=".exe") as file:
        try:
            validate_document(file.name)
            raise AssertionError("Unsupported file was accepted.")
        except ValueError:
            pass

    print("PASSED: Unsupported file rejected")


def test_empty_file():

    with tempfile.NamedTemporaryFile(suffix=".pdf") as file:
        try:
            validate_document(file.name)
            raise AssertionError("Empty file was accepted.")
        except ValueError:
            pass

    print("PASSED: Empty file rejected")


def test_upload_uses_gemini_client():

    fake_response = Mock()
    fake_response.name = "files/test123"
    fake_response.display_name = "sample.pdf"
    fake_response.mime_type = "application/pdf"
    fake_response.size_bytes = 100

    with tempfile.NamedTemporaryFile(suffix=".pdf") as file:
        file.write(b"sample pdf content")
        file.flush()

        with patch(
            "document_ingestion.file_api_service.client.files.upload",
            return_value=fake_response
        ) as upload_mock:

            result = upload_document(file.name)

            upload_mock.assert_called_once()
            assert result.name == "files/test123"

    print("PASSED: Gemini upload integration mock")


if __name__ == "__main__":

    test_valid_pdf()
    test_valid_image()
    test_unsupported_file()
    test_empty_file()
    test_upload_uses_gemini_client()

    print("\nALL FILE API SERVICE TESTS PASSED!")
