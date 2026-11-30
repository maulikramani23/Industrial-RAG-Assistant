
import numpy as np

from src.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings
)


# Industrial troubleshooting examples
sentences = [
    "Check the motor parameters.",
    "Inspect the motor configuration.",
    "The encoder connection may be faulty.",
    "The weather is sunny today."
]


print("\nEMBEDDING GENERATION TEST")
print("-------------------------")

# Step 1: Load the embedding model
print("\nLoading embedding model...")

model = load_embedding_model()

print("Embedding model loaded successfully!")


# Step 2: Generate embeddings
print("\nGenerating embeddings...")

embeddings = generate_embeddings(
    texts=sentences,
    model=model
)


# Step 3: Display results
print("\nEmbedding results:")

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)
print("Vector dimensions:", embeddings.shape[1])

print("\nFirst sentence:")
print(sentences[0])

print("\nFirst sentence embedding (first 10 values):")
print(embeddings[0][:10])


# Step 4: Calculate cosine similarities
similarities = embeddings @ embeddings.T

print("\nCOSINE SIMILARITY RESULTS")
print("-------------------------")

print(
    "Motor parameters vs motor configuration:",
    round(float(similarities[0, 1]), 4)
)

print(
    "Motor parameters vs encoder connection:",
    round(float(similarities[0, 2]), 4)
)

print(
    "Motor parameters vs weather:",
    round(float(similarities[0, 3]), 4)
)


# Step 5: Verify the embeddings
assert embeddings.shape == (4, 384)
assert np.all(np.isfinite(embeddings))
assert np.allclose(
    np.linalg.norm(embeddings, axis=1),
    1.0,
    atol=1e-5
)

assert similarities[0, 1] > similarities[0, 3]

print("\nAll embedding tests passed!")
