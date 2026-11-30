
from pathlib import Path

import chromadb
import numpy as np


# Local database directory
CHROMA_PATH = ".chroma"

# Collection name
COLLECTION_NAME = "industrial_documents"


def create_vector_store():
    """
    Create or connect to a persistent ChromaDB collection.

    The database is stored locally and remains available
    after the Python application is closed.
    """

    Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def add_chunks(
    collection,
    chunks: list[dict],
    embeddings: np.ndarray
):
    """
    Store document chunks, embeddings and metadata in ChromaDB.

    Args:
        collection: ChromaDB collection.
        chunks: Processed document chunks.
        embeddings: Numerical embeddings for those chunks.
    """

    if len(chunks) != len(embeddings):
        raise ValueError(
            "The number of chunks must match the number of embeddings."
        )

    if not chunks:
        return

    ids = []

    for chunk in chunks:
        metadata = chunk["metadata"]

        # Create a unique ID for each document chunk
        chunk_id = (
            f"{metadata['source']}_"
            f"page_{metadata['page']}_"
            f"chunk_{metadata['chunk_index']}"
        )

        ids.append(chunk_id)

    collection.upsert(
        ids=ids,
        documents=[chunk["text"] for chunk in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[chunk["metadata"] for chunk in chunks]
    )

    print(f"Successfully stored {len(chunks)} chunks in ChromaDB.")


def search_similar_chunks(
    collection,
    query_embedding: np.ndarray,
    n_results: int = 5
) -> dict:
    """
    Search ChromaDB for document chunks similar to a question.

    Args:
        collection: ChromaDB collection.
        query_embedding: Embedding of the user's question.
        n_results: Maximum number of results to retrieve.

    Returns:
        Matching documents, metadata and distances.
    """

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if collection.count() == 0:
        return {
            "ids": [[]],
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(n_results, collection.count())
    )

    return results
