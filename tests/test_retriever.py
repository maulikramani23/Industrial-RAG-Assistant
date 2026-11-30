
from src.retrieval.retriever import retrieve_documents


print("\nCACHED RETRIEVER TEST")
print("---------------------")


# First question
question_1 = (
    "How can I configure PROFINET communication "
    "with an S7-1200 PLC?"
)

print("\nFirst retrieval:")

results_1 = retrieve_documents(
    question=question_1,
    top_k=5
)

assert len(results_1) > 0

print("Retrieved documents:", len(results_1))


# Second question
question_2 = (
    "How do I assign an IP address to an S7-1200 CPU?"
)

print("\nSecond retrieval:")

results_2 = retrieve_documents(
    question=question_2,
    top_k=5
)

assert len(results_2) > 0

print("Retrieved documents:", len(results_2))


# Verify model caching
from src.retrieval.retriever import get_embedding_model

assert get_embedding_model.cache_info().currsize == 1

print("\nEmbedding model cache information:")
print(get_embedding_model.cache_info())

print("\nAll cached retriever tests passed!")
