
from src.retrieval.retriever import retrieve_documents

from src.retrieval.bm25_search import retrieve_bm25


# RRF ranking parameter
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    rrf_k: int = DEFAULT_RRF_K
) -> list[dict]:
    """
    Combine multiple ranked search results using
    Reciprocal Rank Fusion (RRF).

    RRF score = sum(1 / (k + rank))

    Lower rank numbers represent better results.
    """

    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")

    fused_results = {}

    # Process each ranked result list
    for ranked_list in ranked_lists:

        for rank, document in enumerate(
            ranked_list,
            start=1
        ):

            document_id = document["id"]

            # Create an entry for a new document
            if document_id not in fused_results:

                fused_results[document_id] = {
                    "id": document_id,
                    "text": document["text"],
                    "metadata": document["metadata"],
                    "rrf_score": 0.0,
                    "retrieval_methods": []
                }

            # Calculate RRF score
            fused_results[document_id]["rrf_score"] += (
                1.0 / (rrf_k + rank)
            )

            # Record retrieval method
            method = document.get("retrieval_method")

            if method and method not in (
                fused_results[document_id]["retrieval_methods"]
            ):
                fused_results[document_id]["retrieval_methods"].append(
                    method
                )

    # Sort documents by combined RRF score
    results = sorted(
        fused_results.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return results


def retrieve_hybrid(
    question: str,
    top_k: int = 5,
    candidate_k: int = 10,
    rrf_k: int = DEFAULT_RRF_K
) -> list[dict]:
    """
    Retrieve documents using both semantic and keyword search,
    then combine their rankings using RRF.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("top_k and candidate_k must be positive.")

    # Step 1: Semantic vector search
    vector_results = retrieve_documents(
        question=question,
        top_k=candidate_k
    )

    # Add document IDs and retrieval method
    for document in vector_results:

        metadata = document["metadata"]

        document["id"] = (
            f"{metadata['source']}_"
            f"page_{metadata['page']}_"
            f"chunk_{metadata['chunk_index']}"
        )

        document["retrieval_method"] = "vector"

    # Step 2: BM25 keyword search
    bm25_results = retrieve_bm25(
        question=question,
        top_k=candidate_k
    )

    # Add retrieval method
    for document in bm25_results:
        document["retrieval_method"] = "bm25"

    # Step 3: Combine rankings using RRF
    fused_results = reciprocal_rank_fusion(
        ranked_lists=[
            vector_results,
            bm25_results
        ],
        rrf_k=rrf_k
    )

    # Step 4: Return top-ranked documents
    return fused_results[:top_k]
