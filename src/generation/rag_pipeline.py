
from src.retrieval.hybrid_search import retrieve_hybrid

from src.retrieval.reranker import rerank_documents

from src.generation.answer_generator import generate_answer


def ask_question(
    question: str,
    top_k: int = 5,
    candidate_k: int = 30
) -> dict:
    """
    Execute the complete advanced RAG pipeline.

    1. Retrieve candidates using vector search and BM25.
    2. Combine rankings using Reciprocal Rank Fusion.
    3. Rerank candidates using a Cross-Encoder.
    4. Generate an answer using the local LLM.
    5. Return the answer and source references.
    """

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError(
            "top_k and candidate_k must be positive."
        )

    # Step 1: Hybrid retrieval and RRF
    print("\nPerforming hybrid retrieval...")

    hybrid_documents = retrieve_hybrid(
        question=question,
        top_k=candidate_k * 2,
        candidate_k=candidate_k
    )

    # Step 2: Cross-Encoder reranking
    print("\nReranking retrieved documents...")

    retrieved_documents = rerank_documents(
    question=question,
    documents=hybrid_documents,
    top_k=top_k,
    min_score=6.4
)

    # Step 3: Generate answer
    print("\nGenerating answer...")

    answer = generate_answer(
        question=question,
        retrieved_documents=retrieved_documents
    )

    # Step 4: Extract source references
    sources = []

    for document in retrieved_documents:

        metadata = document["metadata"]

        source_reference = {
            "source": metadata["source"],
            "page": metadata["page"],
            "chunk_index": metadata["chunk_index"]
        }

        if source_reference not in sources:
            sources.append(source_reference)

    # Step 5: Return complete result
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": len(retrieved_documents)
    }
