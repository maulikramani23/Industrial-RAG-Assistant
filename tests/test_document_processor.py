from src.document_processing.document_processor import process_pdf


# Path to our existing sample PDF
pdf_path = "data/raw/sample_manual.pdf"


# Process the PDF
chunks = process_pdf(
    file_path=pdf_path,
    chunk_size=500,
    chunk_overlap=100
)


# Display the results
print("\nDOCUMENT PROCESSING TEST")
print("------------------------")

print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {index}")
    print("Source:", chunk["metadata"]["source"])
    print("Page:", chunk["metadata"]["page"])
    print("Chunk index:", chunk["metadata"]["chunk_index"])
    print("Text:", chunk["text"])


# Verify the results
assert len(chunks) > 0
assert chunks[0]["metadata"]["source"] == "sample_manual.pdf"
assert chunks[0]["metadata"]["page"] == 1
assert chunks[0]["metadata"]["chunk_index"] == 1
assert "Grinding wheel speed troubleshooting." in chunks[0]["text"]

print("\nAll document processing tests passed!")