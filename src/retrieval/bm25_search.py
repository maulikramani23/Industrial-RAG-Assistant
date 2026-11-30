
import re

from rank_bm25 import BM25Okapi

from src.retrieval.vector_store import create_vector_store


def tokenize_text(text: str) -> list[str]:
    """
    Convert text into lowercase tokens.

    Preserve technical terms containing letters,
    numbers, underscores, dots and hyphens.
    """

    return re.findall(
        r"[a-zA-Z0-9_]+(?:[.-][a-zA-Z0-9_]+)*",
        text.lower()
    )


def retrieve_bm25(
    question: str,
    top_k: int = 5
) -> list[dict]:
    """
    Retrieve document chunks using BM25 keyword search.

    Documents are loaded from the existing ChromaDB collection.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Step 1: Connect to ChromaDB
    collection = create_vector_store()

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # Step 2: Retrieve all stored document chunks
    stored_documents = collection.get(
        include=["documents", "metadatas"]
    )

    documents = stored_documents["documents"]
    metadatas = stored_documents["metadatas"]
    ids = stored_documents["ids"]

    # Step 3: Tokenize document text
    tokenized_documents = [
        tokenize_text(document)
        for document in documents
    ]

    # Step 4: Build BM25 index
    bm25 = BM25Okapi(tokenized_documents)

    # Step 5: Tokenize user question
    tokenized_question = tokenize_text(question)

    if not tokenized_question:
        return []

    # Step 6: Calculate BM25 relevance scores
    scores = bm25.get_scores(tokenized_question)

    # Step 7: Rank documents by score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    # Step 8: Format top results
    results = []

    for index in ranked_indices[:top_k]:

        # Do not return documents with no keyword match
        if scores[index] <= 0:
            continue

        results.append({
            "id": ids[index],
            "text": documents[index],
            "metadata": metadatas[index],
            "score": float(scores[index])
        })

    return results
