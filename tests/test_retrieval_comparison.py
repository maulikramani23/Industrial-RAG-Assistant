
from src.retrieval.retriever import retrieve_documents
from src.retrieval.bm25_search import retrieve_bm25


question = (
    "How can I configure PROFINET communication "
    "with an S7-1200 PLC?"
)

candidate_k = 30

print("\nRETRIEVAL COMPARISON")
print("--------------------")

# Vector search
vector_results = retrieve_documents(
    question=question,
    top_k=candidate_k
)

# BM25 search
bm25_results = retrieve_bm25(
    question=question,
    top_k=candidate_k
)


# Extract document IDs using the ChromaDB ID convention
def get_document_id(document):
    metadata = document["metadata"]

    return (
        f"{metadata['source']}_"
        f"page_{metadata['page']}_"
        f"chunk_{metadata['chunk_index']}"
    )


vector_ids = {
    get_document_id(document)
    for document in vector_results
}

bm25_ids = {
    document["id"]
    for document in bm25_results
}


# Extract document IDs using the ChromaDB ID convention
def get_document_id(document):
    metadata = document["metadata"]

    return (
        f"{metadata['source']}_"
        f"page_{metadata['page']}_"
        f"chunk_{metadata['chunk_index']}"
    )


vector_ids = {
    get_document_id(document)
    for document in vector_results
}

bm25_ids = {
    document["id"]
    for document in bm25_results
}

common_ids = vector_ids.intersection(bm25_ids)


# Display the common documents and their ranking positions
print("\nCOMMON DOCUMENTS AND RANKINGS")
print("-----------------------------")

for document_id in sorted(common_ids):

    vector_rank = next(
        index
        for index, document in enumerate(vector_results, start=1)
        if get_document_id(document) == document_id
    )

    bm25_rank = next(
        index
        for index, document in enumerate(bm25_results, start=1)
        if document["id"] == document_id
    )

    print(f"\nDocument: {document_id}")
    print("Vector rank:", vector_rank)
    print("BM25 rank:", bm25_rank)


# Display the top 5 vector results
print("\nTOP 5 VECTOR SEARCH RESULTS")
print("---------------------------")

for index, document in enumerate(vector_results[:5], start=1):

    print(f"\nRank {index}")
    print("Page:", document["metadata"]["page"])
    print("Text:", document["text"][:300])


# Display the top 5 BM25 results
print("\nTOP 5 BM25 SEARCH RESULTS")
print("-------------------------")

for index, document in enumerate(bm25_results[:5], start=1):

    print(f"\nRank {index}")
    print("Page:", document["metadata"]["page"])
    print("BM25 score:", round(document["score"], 4))
    print("Text:", document["text"][:300])


print("\nRetrieval comparison completed!")