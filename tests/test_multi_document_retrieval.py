
from src.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings
)

from src.retrieval.vector_store import (
    create_vector_store,
    search_similar_chunks
)


print("\nMULTI-DOCUMENT RETRIEVAL TEST")
print("-----------------------------")


# Step 1: Connect to the existing ChromaDB collection
collection = create_vector_store()

print("Total chunks in database:", collection.count())


# Step 2: Load the embedding model
print("\nLoading embedding model...")

model = load_embedding_model()

print("Embedding model loaded!")


# Step 3: Ask a technical question
question = (
    "How can I configure PROFINET communication "
    "with an S7-1200 PLC?"
)

print("\nSEARCH QUESTION")
print("----------------")
print(question)


# Step 4: Generate the question embedding
query_embedding = generate_embeddings(
    texts=[question],
    model=model
)[0]


# Step 5: Retrieve relevant chunks
results = search_similar_chunks(
    collection=collection,
    query_embedding=query_embedding,
    n_results=5
)


# Step 6: Display retrieved information
print("\nRETRIEVED DOCUMENTS")
print("-------------------")

assert len(results["ids"][0]) > 0, "No documents retrieved!"

for index, document in enumerate(
    results["documents"][0],
    start=1
):
    metadata = results["metadatas"][0][index - 1]
    distance = results["distances"][0][index - 1]

    print(f"\nResult {index}")
    print("Source:", metadata["source"])
    print("Page:", metadata["page"])
    print("Chunk:", metadata["chunk_index"])
    print("Cosine distance:", round(distance, 4))
    print("Text:", document[:500])


print("\nMulti-document retrieval test completed!")
