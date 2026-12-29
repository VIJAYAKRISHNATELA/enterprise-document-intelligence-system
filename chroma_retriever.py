
import chromadb

from config import CHROMA_DB_PATH, COLLECTION_NAME


# Ensure the project-local database directory exists
CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)


# Connect to the project-local persistent ChromaDB database
chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DB_PATH)
)


# Access the existing collection or create it if it doesn't exist
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME
)


# Retrieve stored documents
data = collection.get(
    include=["documents", "metadatas"]
)


# Display database information
print("\n========== CHROMADB CONNECTION ==========")
print("Database connected successfully!")
print("Database path:", CHROMA_DB_PATH)
print("Collection:", collection.name)
print("Total documents:", len(data["ids"]))


# Display the first document
print("\n========== FIRST DOCUMENT ==========")

if data["ids"]:
    print("Document ID:", data["ids"][0])

    metadata = data["metadatas"][0] or {}

    print("Title:", metadata.get("title", "Not available"))

    document = data["documents"][0]

    if document:
        print("Content:", document[:300])
    else:
        print("Content: Not available")
else:
    print("No documents found in the collection.")
