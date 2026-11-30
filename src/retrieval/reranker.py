
from functools import lru_cache

from sentence_transformers import CrossEncoder


# Default Cross-Encoder model
DEFAULT_RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


@lru_cache(maxsize=1)
def load_reranker(
    model_name: str = DEFAULT_RERANKER_MODEL
) -> CrossEncoder:
    """
    Load the Cross-Encoder model once and reuse it.
    """

    print("Loading Cross-Encoder model...")

    return CrossEncoder(model_name)


def rerank_documents(
    question: str,
    documents: list[dict],
    top_k: int = 5,
    min_score: float | None = None,
    model_name: str = DEFAULT_RERANKER_MODEL
) -> list[dict]:
    """
    Rerank retrieved document passages using a Cross-Encoder.

    The model evaluates each question-passage pair together.
    Higher scores indicate greater predicted relevance.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    if not documents:
        return []

    reranker = load_reranker(model_name)

    # Create question-document pairs
    pairs = [
        (question, document["text"])
        for document in documents
    ]

    # Calculate relevance scores
    scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    # Attach scores to copied document dictionaries
    reranked_documents = []

    for document, score in zip(documents, scores):

        result = document.copy()
        result["rerank_score"] = float(score)

        reranked_documents.append(result)

        # Sort documents by Cross-Encoder relevance score
    reranked_documents.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Optionally remove low-scoring passages
    if min_score is not None:

        reranked_documents = [
            document
            for document in reranked_documents
            if document["rerank_score"] >= min_score
        ]

    return reranked_documents[:top_k]
