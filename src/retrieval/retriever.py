
from functools import lru_cache

from src.embeddings.embedding_model import (
    load_embedding_model,
    generate_embeddings
)

from src.retrieval.vector_store import (
    create_vector_store,
    search_similar_chunks
)


DEFAULT_TOP_K = 5


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Load the embedding model once and reuse it
    for subsequent retrieval requests.
    """
    print("Loading embedding model...")

    return load_embedding_model()


def retrieve_documents(
    question: str,
    top_k: int = DEFAULT_TOP_K
) -> list[dict]:
    """
    Retrieve the most relevant document chunks
    for a user's technical question.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Step 1: Get the cached embedding model
    model = get_embedding_model()

    # Step 2: Generate question embedding
    query_embedding = generate_embeddings(
        texts=[question],
        model=model
    )[0]

    # Step 3: Connect to ChromaDB
    collection = create_vector_store()

    # Step 4: Retrieve similar document chunks
    results = search_similar_chunks(
        collection=collection,
        query_embedding=query_embedding,
        n_results=top_k
    )

    # Step 5: Format retrieved results
    retrieved_documents = []

    for index, document in enumerate(
        results["documents"][0]
    ):
        metadata = results["metadatas"][0][index]
        distance = results["distances"][0][index]

        retrieved_documents.append({
            "text": document,
            "metadata": metadata,
            "distance": float(distance)
        })

    return retrieved_documents
