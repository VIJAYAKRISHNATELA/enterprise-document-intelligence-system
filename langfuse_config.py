
from pathlib import Path

from dotenv import load_dotenv
from langfuse import get_client


# Locate the project directory
BASE_DIR = Path(__file__).resolve().parent

# Load DAY48 environment variables
load_dotenv(BASE_DIR / ".env")

# Initialize LangFuse client
langfuse = get_client()

print("LangFuse client initialized successfully!")
