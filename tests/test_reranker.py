
from src.retrieval.hybrid_search import retrieve_hybrid

from src.retrieval.reranker import rerank_documents


question = (
    "How can I configure PROFINET communication "
    "with an S7-1200 PLC?"
)

print("\nCROSS-ENCODER RERANKING TEST")
print("----------------------------")

# Step 1: Retrieve candidates using hybrid search
print("\nRetrieving candidate documents...")

candidates = retrieve_hybrid(
    question=question,
    top_k=60,
    candidate_k=30
)

print("Candidates retrieved:", len(candidates))


# Step 2: Rerank candidates
print("\nReranking candidates...")

results = rerank_documents(
    question=question,
    documents=candidates,
    top_k=5
)


# Step 3: Display results
print("\nTOP 5 RERANKED RESULTS")
print("----------------------")

for index, result in enumerate(results, start=1):

    metadata = result["metadata"]

    print(f"\nRank: {index}")
    print("Source:", metadata["source"])
    print("Page:", metadata["page"])
    print("Chunk:", metadata["chunk_index"])
    print("RRF score:", round(result["rrf_score"], 6))
    print(
        "Cross-Encoder score:",
        round(result["rerank_score"], 4)
    )
    print("Text:", result["text"][:400])


# Step 4: Basic validation
assert len(results) <= 5

assert all(
    "rerank_score" in result
    for result in results
)

assert all(
    results[index]["rerank_score"]
    >= results[index + 1]["rerank_score"]
    for index in range(len(results) - 1)
)

print("\nAll Cross-Encoder tests passed!")
