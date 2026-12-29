
from pathlib import Path

from config import client


SUPPORTED_MIME_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def validate_document(file_path):
    """Validate a supported local document before uploading."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not path.is_file():
        raise ValueError("The supplied path is not a file.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_MIME_TYPES:
        raise ValueError(
            f"Unsupported file type: {extension}. "
            "Supported types: PDF, PNG, JPG, JPEG, WEBP."
        )

    if path.stat().st_size == 0:
        raise ValueError("The document is empty.")

    return path


def upload_document(file_path):
    """Upload a validated PDF or image to Gemini File API."""

    path = validate_document(file_path)

    uploaded_file = client.files.upload(
        file=str(path)
    )

    print("\n========== DOCUMENT UPLOAD ==========")
    print("Upload successful!")
    print("File name:", uploaded_file.name)
    print("Display name:", uploaded_file.display_name)
    print("MIME type:", uploaded_file.mime_type)
    print("File size:", uploaded_file.size_bytes)

    return uploaded_file


def retrieve_uploaded_document(file_name):
    """Retrieve an existing Gemini File API resource."""

    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError("A valid Gemini file name is required.")

    return client.files.get(name=file_name)
