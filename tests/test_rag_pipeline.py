
from src.generation.rag_pipeline import ask_question


question = (
    "How can I configure PROFINET communication "
    "with an S7-1200 PLC?"
)


print("\nCOMPLETE RAG PIPELINE TEST")
print("--------------------------")

print("\nQuestion:")
print(question)


result = ask_question(
    question=question,
    top_k=5
)
print("\nRETRIEVED PASSAGE DETAILS")
print("-------------------------")

from src.retrieval.hybrid_search import retrieve_hybrid
from src.retrieval.reranker import rerank_documents

candidates = retrieve_hybrid(
    question=question,
    top_k=60,
    candidate_k=30
)

retrieved_documents = rerank_documents(
    question=question,
    documents=candidates,
    top_k=5,
    min_score=6.4
)

for index, document in enumerate(retrieved_documents, start=1):

    print(f"\nSource S{index}")
    print("PDF page:", document["metadata"]["page"])
    print("Reranker score:", round(document["rerank_score"], 4))
    print("Passage:")
    print(document["text"][:1000])


print("\nGENERATED ANSWER")
print("----------------")
print(result["answer"])


print("\nRETRIEVED SOURCES")
print("-----------------")

for source in result["sources"]:

    print(
        f"Source: {source['source']} | "
        f"Page: {source['page']} | "
        f"Chunk: {source['chunk_index']}"
    )


print("\nTotal retrieved chunks:", result["retrieved_chunks"])


# Verify pipeline output
assert result["question"] == question
assert isinstance(result["answer"], str)
assert len(result["answer"]) > 0
assert result["retrieved_chunks"] > 0
assert len(result["sources"]) > 0

print("\nComplete RAG pipeline test passed!")
