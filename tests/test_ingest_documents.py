
from src.retrieval.ingest_documents import ingest_pdf_directory


print("\nMULTI-PDF INGESTION TEST")
print("------------------------")


# Process all PDFs inside data/raw
results = ingest_pdf_directory(
    directory="data/raw",
    chunk_size=500,
    chunk_overlap=100
)


# Display ingestion results
print("\nINGESTION RESULTS")
print("-----------------")

print("PDF files processed:", results["files_processed"])
print("Chunks processed:", results["chunks_processed"])
print("Total chunks in ChromaDB:", results["collection_count"])


# Verify the results
assert results["files_processed"] > 0
assert results["chunks_processed"] > 0
assert results["collection_count"] > 0

print("\nAll PDF ingestion tests passed!")

