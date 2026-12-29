
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


# Project directory
BASE_DIR = Path(__file__).resolve().parent


# Load environment variables
load_dotenv(BASE_DIR / ".env")


# Read Gemini API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# Initialize Gemini client
client = genai.Client(api_key=GEMINI_API_KEY)


# Embedding model
EMBEDDING_MODEL = "gemini-embedding-001"


# ChromaDB configuration
CHROMA_DB_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "wikipedia_collection"


print("Gemini client initialized successfully!")
print("Embedding model:", EMBEDDING_MODEL)
print("ChromaDB path:", CHROMA_DB_PATH)
