
from src.retrieval.retriever import retrieve_documents
from src.retrieval.bm25_search import retrieve_bm25
from src.retrieval.hybrid_search import retrieve_hybrid
from src.retrieval.reranker import rerank_documents

from tests.evaluation_questions import EVALUATION_QUESTIONS


# Evaluation configuration
TOP_K = 5
CANDIDATE_K = 30


def get_unique_pages(
    documents: list[dict],
    top_k: int = TOP_K
) -> list[int]:
    """
    Extract unique PDF page numbers.

    Preserve retrieval order and count each page once.
    Return at most top_k unique pages.
    """

    pages = []

    for document in documents:

        page = document["metadata"]["page"]

        if page not in pages:
            pages.append(page)

        if len(pages) >= top_k:
            break

    return pages


def calculate_metrics(
    retrieved_pages: list[int],
    expected_pages: list[int]
) -> dict:
    """
    Calculate page-level Precision@K and Recall@K.
    """

    relevant_pages = set(expected_pages)
    retrieved_set = set(retrieved_pages)

    relevant_retrieved = len(
        relevant_pages.intersection(retrieved_set)
    )

    precision = (
        relevant_retrieved / len(retrieved_pages)
        if retrieved_pages else 0.0
    )

    recall = (
        relevant_retrieved / len(relevant_pages)
        if relevant_pages else 0.0
    )

    return {
        "precision": precision,
        "recall": recall
    }


def validate_evaluation_questions():
    """
    Check that the evaluation dataset is valid.
    """

    if not EVALUATION_QUESTIONS:
        raise ValueError(
            "The evaluation dataset is empty."
        )

    for item in EVALUATION_QUESTIONS:

        required_fields = {
            "id",
            "question",
            "topic",
            "expected_pages"
        }

        if not required_fields.issubset(item):
            raise ValueError(
                f"Invalid evaluation question: {item}"
            )

        if not item["question"].strip():
            raise ValueError(
                f"Question {item['id']} is empty."
            )

        if not item["expected_pages"]:
            raise ValueError(
                f"Question {item['id']} has no expected pages."
            )

        if not all(
            isinstance(page, int) and page > 0
            for page in item["expected_pages"]
        ):
            raise ValueError(
                f"Question {item['id']} contains invalid page numbers."
            )


def evaluate_retrieval():

    validate_evaluation_questions()

    methods = [
        "Vector Search",
        "BM25 Search",
        "Hybrid Search",
        "Hybrid + Cross-Encoder"
    ]

    results = {
        method: {
            "precision": [],
            "recall": []
        }
        for method in methods
    }

    print("\nINDUSTRIAL RAG RETRIEVAL EVALUATION")
    print("===================================")

    for item in EVALUATION_QUESTIONS:

        question_id = item["id"]
        question = item["question"]
        expected_pages = item["expected_pages"]

        print("\n" + "=" * 65)
        print(f"QUESTION {question_id}: {item['topic']}")
        print("=" * 65)

        print("Question:", question)
        print("Expected pages:", expected_pages)

        # 1. Vector Search
        vector_documents = retrieve_documents(
            question=question,
            top_k=TOP_K
        )

        # 2. BM25 Search
        bm25_documents = retrieve_bm25(
            question=question,
            top_k=TOP_K
        )

        # 3. Hybrid Search with RRF
        hybrid_documents = retrieve_hybrid(
            question=question,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K
        )

        # 4. Hybrid Search followed by Cross-Encoder
        hybrid_candidates = retrieve_hybrid(
            question=question,
            top_k=CANDIDATE_K * 2,
            candidate_k=CANDIDATE_K
        )

        reranked_documents = rerank_documents(
            question=question,
            documents=hybrid_candidates,
            top_k=TOP_K
        )

        retrieved_results = {
            "Vector Search": vector_documents,
            "BM25 Search": bm25_documents,
            "Hybrid Search": hybrid_documents,
            "Hybrid + Cross-Encoder": reranked_documents
        }

        # Evaluate each retrieval method
        for method, documents in retrieved_results.items():

            retrieved_pages = get_unique_pages(
                documents,
                top_k=TOP_K
            )

            metrics = calculate_metrics(
                retrieved_pages=retrieved_pages,
                expected_pages=expected_pages
            )

            results[method]["precision"].append(
                metrics["precision"]
            )

            results[method]["recall"].append(
                metrics["recall"]
            )

            print(f"\n{method}")
            print("Retrieved unique pages:", retrieved_pages)

            print(
                f"Precision@{TOP_K}: "
                f"{metrics['precision']:.3f}"
            )

            print(
                f"Recall@{TOP_K}: "
                f"{metrics['recall']:.3f}"
            )

    # Calculate average metrics
    print("\n\nFINAL EVALUATION SUMMARY")
    print("========================")

    print(
        f"\n{'Method':<27}"
        f"{'Precision@5':<16}"
        f"{'Recall@5':<12}"
    )

    print("-" * 55)

    for method in methods:

        average_precision = (
            sum(results[method]["precision"])
            / len(results[method]["precision"])
        )

        average_recall = (
            sum(results[method]["recall"])
            / len(results[method]["recall"])
        )

        print(
            f"{method:<27}"
            f"{average_precision:<16.3f}"
            f"{average_recall:<12.3f}"
        )

    print("\nRetrieval evaluation completed!")


if __name__ == "__main__":
    evaluate_retrieval()
