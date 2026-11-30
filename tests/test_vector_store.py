
from src.document_processing.document_processor import process_pdf

from src.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings
)

from src.retrieval.vector_store import (
    create_vector_store,
    add_chunks,
    search_similar_chunks
)


print("\nCHROMADB VECTOR STORE TEST")
print("--------------------------")


# Step 1: Process the industrial PDF
print("\nProcessing PDF...")

chunks = process_pdf(
    file_path="data/raw/sample_manual.pdf",
    chunk_size=500,
    chunk_overlap=100
)

print("Processed chunks:", len(chunks))


# Step 2: Load the embedding model
print("\nLoading embedding model...")

model = load_embedding_model()

print("Embedding model loaded!")


# Step 3: Generate document embeddings
print("\nGenerating document embeddings...")

embeddings = generate_embeddings(
    texts=[chunk["text"] for chunk in chunks],
    model=model
)

print("Embedding shape:", embeddings.shape)


# Step 4: Connect to ChromaDB
print("\nConnecting to ChromaDB...")

collection = create_vector_store()

print("Collection created or connected!")
print("Existing collection entries:", collection.count())


# Step 5: Store document chunks and embeddings
print("\nStoring document chunks...")

add_chunks(
    collection=collection,
    chunks=chunks,
    embeddings=embeddings
)

print("Total entries in collection:", collection.count())


# Step 6: Search using a technical question
question = "How can I troubleshoot grinding wheel speed problems?"

print("\nSEARCH QUERY")
print("------------")
print(question)


# Generate the question embedding
query_embedding = generate_embeddings(
    texts=[question],
    model=model
)[0]


# Search ChromaDB
results = search_similar_chunks(
    collection=collection,
    query_embedding=query_embedding,
    n_results=5
)


# Step 7: Display search results
print("\nRETRIEVED DOCUMENTS")
print("-------------------")

assert len(results["ids"][0]) > 0, "No documents retrieved!"

for index, document in enumerate(results["documents"][0], start=1):

    metadata = results["metadatas"][0][index - 1]
    distance = results["distances"][0][index - 1]

    print(f"\nResult {index}")
    print("Source:", metadata["source"])
    print("Page:", metadata["page"])
    print("Chunk:", metadata["chunk_index"])
    print("Cosine distance:", round(distance, 4))
    print("Text:", document)


# Step 8: Verify retrieval
assert results["metadatas"][0][0]["source"] == "sample_manual.pdf"
assert results["metadatas"][0][0]["page"] == 1

print("\nAll ChromaDB vector store tests passed!")
