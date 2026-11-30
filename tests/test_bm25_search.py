
from src.retrieval.bm25_search import retrieve_bm25


print("\nBM25 KEYWORD SEARCH TEST")
print("------------------------")


# Test 1: Search for a technical keyword
question = "PROFINET S7-1200"

print("\nSearch question:")
print(question)


results = retrieve_bm25(
    question=question,
    top_k=5
)


print("\nBM25 SEARCH RESULTS")
print("-------------------")

for index, result in enumerate(results, start=1):

    metadata = result["metadata"]

    print(f"\nResult {index}")
    print("Source:", metadata["source"])
    print("Page:", metadata["page"])
    print("Chunk:", metadata["chunk_index"])
    print("BM25 score:", round(result["score"], 4))
    print("Text:", result["text"][:400])


# Verify results
assert len(results) > 0, "BM25 returned no results!"

assert all(
    result["score"] > 0
    for result in results
)

assert all(
    "text" in result and "metadata" in result
    for result in results
)


# Test 2: Search for an exact technical term
print("\n\nSECOND SEARCH TEST")
print("-------------------")

question = "PROFINET"

print("Search question:", question)

results = retrieve_bm25(
    question=question,
    top_k=5
)

print("Results found:", len(results))

assert len(results) > 0

print("\nAll BM25 tests passed!")
