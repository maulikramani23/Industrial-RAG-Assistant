
from src.retrieval.hybrid_search import retrieve_hybrid


print("\nHYBRID SEARCH TEST")
print("------------------")


question = (
    "How can I configure PROFINET communication "
    "with an S7-1200 PLC?"
)


print("\nSearch question:")
print(question)


# Retrieve documents using hybrid search
results = retrieve_hybrid(
    question=question,
    top_k=5,
    candidate_k=10
)


print("\nHYBRID SEARCH RESULTS")
print("---------------------")


for index, result in enumerate(results, start=1):

    metadata = result["metadata"]

    print(f"\nResult {index}")
    print("Source:", metadata["source"])
    print("Page:", metadata["page"])
    print("Chunk:", metadata["chunk_index"])
    print("RRF score:", round(result["rrf_score"], 6))
    print("Retrieved by:", result["retrieval_methods"])
    print("Text:", result["text"][:400])


# Verify results
assert len(results) > 0

assert all(
    result["rrf_score"] > 0
    for result in results
)

assert all(
    "vector" in result["retrieval_methods"]
    or "bm25" in result["retrieval_methods"]
    for result in results
)

print("\nAll hybrid search tests passed!")
